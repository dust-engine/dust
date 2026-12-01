use bevy::{
    asset::Asset,
    math::{IVec3, UVec3, Vec3},
    reflect::TypePath,
};
use dust_vdb::AttributeAllocator;
use pumicite::{Allocator, ash::vk, buffer::ManagedBuffer};

use crate::{VoxGpuMaterial, VoxPalette};

/// A leaf's value in the tree, which the shaders read as `Block`
/// (vox_common.slang), after the occupancy mask.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VoxLeafNode {
    /// 10 bits for X, Y, Z.
    coords: u32,
    material_ptr: u32,
    /// The path tracer's paths see a leaf as one box (vox_path_tracer.slang),
    /// with the average material of the leaf's voxels
    /// (`VoxMaterialEditor::settle_attribute`). This is the mean of their
    /// linear albedos, sRGB-encoded as RGBA8 like the palette's colors.
    average_albedo: u32,
    /// The light the box's surface emits (the voxels' sRGB color times their
    /// emission, as the shaders compute it), as RGB9E5: three 9-bit
    /// mantissas with a shared 5-bit exponent (Vulkan's
    /// E5B9G9R9_UFLOAT_PACK32), which covers the palette's `f16` emission.
    average_emission: u32,
}
impl Default for VoxLeafNode {
    fn default() -> Self {
        Self {
            coords: u32::MAX,
            material_ptr: u32::MAX,
            average_albedo: 0,
            average_emission: 0,
        }
    }
}

impl dust_vdb::AttributePtr<u32> for VoxLeafNode {
    fn attribute_ptr(&self) -> u32 {
        self.material_ptr
    }

    fn set_attribute_ptr(&mut self, ptr: u32) {
        self.material_ptr = ptr;
    }
}

impl dust_vdb::AttributePtr<VoxLeafNode> for VoxLeafNode {
    fn attribute_ptr(&self) -> VoxLeafNode {
        self.clone()
    }

    fn set_attribute_ptr(&mut self, ptr: VoxLeafNode) {
        *self = ptr;
    }
}

#[derive(Asset, TypePath)]
pub struct VoxMaterial {
    pub attribute_allocator: AttributeAllocator,
    pub buffer: ManagedBuffer, // Wait so this actually do need to be a managedbuffer.
}
impl VoxMaterial {
    pub fn new(allocator: Allocator) -> Self {
        let buffer = ManagedBuffer::new(
            allocator,
            16 * 1024, // 16 KB to start,
            4,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )
        .unwrap();
        Self {
            attribute_allocator: AttributeAllocator::new_with_capacity(16, 512),
            buffer,
        }
    }

    fn reserve(&mut self, size: u64) {
        if size > self.buffer.size() {
            let mut new_buffer = ManagedBuffer::new(
                self.buffer.allocator().clone(),
                size.next_power_of_two(),
                4,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .unwrap();
            new_buffer.as_slice_mut()[0..self.buffer.size() as usize]
                .copy_from_slice(self.buffer.as_slice());
            self.buffer = new_buffer;
        }
    }
}

/// A material as the tree's accessor edits it, with the palette its values
/// index. When an edit leaves a leaf, the leaf's node gets the average material
/// of its voxels, from the palette's colors (`settle_attribute`).
pub struct VoxMaterialEditor<'a> {
    pub material: &'a mut VoxMaterial,
    pub palette: &'a VoxPalette,
}

impl dust_vdb::Attributes for VoxMaterialEditor<'_> {
    /// 0 .. 255 for the offset into the palette.
    type Value = u8;
    type Ptr = VoxLeafNode;

    fn free_attributes(&mut self, _index: u32, ptr: &Self::Ptr, num_attributes: u32) {
        self.material
            .attribute_allocator
            .free(ptr.material_ptr, num_attributes);
    }

    fn get_attribute(
        &self,
        _index: u32,
        ptr: &Self::Ptr,
        fitted_offset: u32,
        _inflated_offset: u32,
    ) -> Self::Value {
        let slice: &[Self::Value] = bytemuck::cast_slice(self.material.buffer.as_slice());
        slice[ptr.material_ptr as usize + fitted_offset as usize]
    }

    fn copy_attribute(
        &mut self,
        original_leaf: u32,
        new_leaf: u32,
        ptr: &Self::Ptr,
        original_mask: &[usize],
        new_mask: &[usize],
        coords: &UVec3,
    ) -> Self::Ptr {
        let new_len = dust_vdb::mask_count_ones(new_mask);
        let new_ptr = self.material.attribute_allocator.allocate(new_len);
        self.material.reserve(new_ptr as u64 + new_len as u64);

        let mut new_ptr_cur = new_ptr;
        let mut old_ptr_cur = ptr.material_ptr;

        let slice: &mut [Self::Value] =
            bytemuck::cast_slice_mut(self.material.buffer.as_slice_mut());
        for (_, in_original, in_new) in dust_vdb::iter_mask_union(original_mask, new_mask) {
            if in_new && in_original {
                // copy it over
                slice[new_ptr_cur as usize] = slice[old_ptr_cur as usize];
            }
            if in_new {
                new_ptr_cur += 1;
            }
            if in_original {
                old_ptr_cur += 1;
            }
        }
        if original_leaf == new_leaf {
            // In-place re-home: the original range is dead (contract).
            let old_len = dust_vdb::mask_count_ones(original_mask);
            if old_len > 0 {
                self.material
                    .attribute_allocator
                    .free(ptr.material_ptr, old_len);
            }
        }

        let block_coords: UVec3 = coords >> 2;
        let packed_coords = (block_coords.x << 20) | (block_coords.y << 10) | (block_coords.z);
        // The averages carry over until the leaf settles.
        VoxLeafNode {
            coords: packed_coords,
            material_ptr: new_ptr,
            ..*ptr
        }
    }

    /// Averages the materials of the leaf's voxels into the leaf node, for the
    /// path tracer's boxes (vox_path_tracer.slang).
    fn settle_attribute(
        &mut self,
        _leaf: u32,
        mut ptr: VoxLeafNode,
        mask: &[usize],
    ) -> VoxLeafNode {
        // A box shows the voxel faces it covers, so each voxel counts by its
        // faces that border an empty cell or the leaf's edge, and buried
        // voxels don't count. The light those faces emit is spread over the
        // box's whole surface, 96 voxel faces, so the box gives off about as
        // much as they would. Averaged over the voxels instead, a small light
        // made its box's larger surface emit several times more: the
        // emissive room came out 39% too bright, against 9% this way.
        let word = mask[0] as u64;
        let filled = |p: IVec3| {
            p.cmpge(IVec3::ZERO).all()
                && p.cmple(IVec3::splat(3)).all()
                && word >> (p.x << 4 | p.y << 2 | p.z) & 1 != 0
        };
        // The range holds the filled voxels' palette indices in bit order.
        let indices = &self.material.buffer.as_slice()[ptr.material_ptr as usize..];
        let palette: &[VoxGpuMaterial] = bytemuck::cast_slice(self.palette.0.as_slice());
        let mut albedo = Vec3::ZERO;
        let mut emission = Vec3::ZERO;
        let mut faces = 0.0;
        for (rank, bit) in (0..64).filter(|bit| word >> bit & 1 != 0).enumerate() {
            let p = IVec3::new(bit >> 4, bit >> 2 & 3, bit & 3);
            let exposed = [
                IVec3::X,
                IVec3::NEG_X,
                IVec3::Y,
                IVec3::NEG_Y,
                IVec3::Z,
                IVec3::NEG_Z,
            ]
            .into_iter()
            .filter(|&n| !filled(p + n))
            .count() as f32;
            let entry = palette[indices[rank] as usize];
            let srgb = entry.color.truncate().as_vec3() / 255.0;
            let linear = srgb.map(|c| {
                if c <= 0.04045 {
                    c / 12.92
                } else {
                    ((c + 0.055) / 1.055).powf(2.4)
                }
            });
            albedo += linear * exposed;
            // As the shaders compute it.
            emission += srgb * entry.emission as f32 * exposed;
            faces += exposed;
        }
        // An emptied leaf is removed from the tree instead of settling, and
        // some voxel of a leaf borders an empty cell or the leaf's edge, so
        // `faces` isn't 0.
        let albedo = albedo / faces;
        let emission = emission / 96.0;

        let srgb = albedo.map(|c| {
            if c <= 0.0031308 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            }
        });
        let rgb = (srgb.clamp(Vec3::ZERO, Vec3::ONE) * 255.0 + 0.5).as_uvec3();
        ptr.average_albedo = rgb.x | rgb.y << 8 | rgb.z << 16 | 255 << 24;

        // RGB9E5. The shared exponent is the largest channel's, biased by 15,
        // plus one so the 9-bit mantissas stay below 1. A channel stores
        // `value / 2^(exponent - 15 - 9)`, rounded.
        let emission = emission.clamp(Vec3::ZERO, Vec3::splat(65408.0));
        let largest = emission.max_element();
        // log2(0) is -inf, which saturates to i32::MIN, so black gets the
        // smallest exponent.
        let mut exponent = (largest.log2().floor() as i32).max(-16) + 16;
        let mut step = 2f32.powi(exponent - 24);
        if (largest / step + 0.5).floor() >= 512.0 {
            exponent += 1;
            step *= 2.0;
        }
        let mantissas = (emission / step + 0.5).floor().as_uvec3();
        ptr.average_emission =
            mantissas.x | mantissas.y << 9 | mantissas.z << 18 | (exponent as u32) << 27;
        ptr
    }

    fn set_attribute(
        &mut self,
        _index: u32,
        ptr: &Self::Ptr,
        fitted_offset: u32,
        _inflated_offset: u32,
        value: Self::Value,
    ) {
        let slice: &mut [Self::Value] =
            bytemuck::cast_slice_mut(self.material.buffer.as_slice_mut());
        slice[ptr.material_ptr as usize + fitted_offset as usize] = value - 1;
    }
}
