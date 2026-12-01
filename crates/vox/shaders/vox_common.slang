module vox_common;

public struct Block
{
    public uint64_t mask;
    private uint32_t coords_packed;
    public uint32_t material_ptr;
    // The average material of the leaf's voxels, which the path tracer gives
    // the leaf's box (VoxLeafNode in crates/vox/src/material.rs): the mean
    // albedo as sRGB-encoded RGBA8, and the mean emitted light as RGB9E5.
    public uint32_t average_albedo;
    public uint32_t average_emission;

    public property uint32_t3 coords {
        get {
            static const uint32_t mask = ((1 << 10) - 1);
            uint32_t3 min;
            min.x = coords_packed >> 20;
            min.y = (coords_packed >> 10) & mask;
            min.z = coords_packed & mask;
            return min << 2;
        }
    }
};

public struct HitAttribute {
    public uint8_t voxelId;
    public uint8_t normal;
    [mutating]
    public void setNormal(int8_t3 n) {
        int8_t axis = (n.y & 1) * 2 + (n.z & 1) * 4;
        int8_t sign = ((n.x | n.y | n.z) >> 7) & 1;
        this.normal = axis + sign;
    }

    public int8_t3 getNormal() {
        uint8_t axis = this.normal >> 1;               // 0, 1, or 2
        int8_t val = 1 - ((this.normal & 1) << 1); // sign bit: 0 -> +1, 1 -> -1

        int8_t3 d;
        d.x = (axis == 0) ? val : int8_t(0);
        d.y = (axis == 1) ? val : int8_t(0);
        d.z = (axis == 2) ? val : int8_t(0);
        return d;
    }
}

// Usually one would expect the `hitAttributeEXT` value in the closest hit shader to be the one set
// during the intersection shader invocation of the closest hit point. This is the case on NVIDIA GPUs.
// However, on my AMD GPU (6600XT), the `hitAttributeEXT` value seems to reflect the value set during
// the most recent intersection shader invocation instead.
// Meaning that if additional intersection tests were performed after the closest hit, wrong values
// would be reflected in the closest hit shader.
// Here, for NVIDIA GPUs we always set the voxelId. On AMD GPUs we manually make the comparison with gl_RayTmaxEXT.
public __generic<A>
[ForceInline]
[require(glsl_hlsl_spirv, raytracing_intersection)]
bool ReportHitWithAMDWorkaround(float tHit, uint hitKind, A attributes)
{
    __target_switch
    {
    case hlsl:
        __intrinsic_asm "ReportHit($0, $1, $2)";
    case glsl:
    case spirv:
        if (tHit <= RayTCurrent()) {
            [__vulkanHitAttributes]
            static A a;
            a = attributes;
        }
        return __reportIntersection(tHit, hitKind);
    }
}

// A ray direction with a component of exactly zero gives the DDA `t_coef = 1 / dir = inf`, so
// `tMax = inf - inf = NaN` on that axis. Every `step()` against a NaN is 0, `position` never
// advances, and the DDA loop never exits, hanging the GPU (seen as a TDR on AMD). Replacing exact
// zeros with a tiny value keeps every tMax finite; the ray then never steps along that axis.
public float3 ddaSafeDirection(float3 dir) {
    return select(dir == 0.0, float3(1e-20), dir);
}

public struct VoxMaterial {
    // Packed bytes, low → high: type, roughness, metalness, specular.
    private uint32_t packed;
    // sRGB color, packed RGBA8 (little-endian).
    private uint32_t _albedo;
    public half emission;
    public half ior;
    public half transparency;
    public half _padding;

    // 0 = diffuse, 1 = metal, 2 = glass, 3 = emit, 4 = media/cloud.
    public uint8_t materialType() { return uint8_t(packed & 0xFFu); }
    public float roughness() { return float((packed >> 8) & 0xFFu) / 255.0; }
    public float metalness() { return float((packed >> 16) & 0xFFu) / 255.0; }
    public float specular() { return float((packed >> 24) & 0xFFu) / 255.0; }

    // The palette color as 0..1 RGBA, still sRGB-encoded: what goes through the
    // G-buffer's UNORM view (its sRGB view decodes on read) and what emission
    // scales.
    public float4 albedo() {
        uint8_t4 c = bit_cast<uint8_t4>(_albedo);
        return float4(c) / 255.0;
    }

    // Default opaque diffuse (black), matching the Rust `VoxGpuMaterial::DEFAULT`.
    public static VoxMaterial diffuse() {
        VoxMaterial m;
        m.packed = 0u;
        m._albedo = 0u;
        m.emission = half(0.0);
        m.ior = half(1.0);
        m.transparency = half(0.0);
        m._padding = half(0.0);
        return m;
    }
}

public struct VoxModelParams {
    private Block *geometry_info;
    private uint32_t *material_info;
    // Merged 256-entry palette table (color + material), addressed by palette
    // index. Mirrors the Rust `VoxModelParams::palette`.
    private VoxMaterial *palette;
    public float unit_size;
    // The path tracer's rays march the voxels of the leaves they enter before
    // this distance, and see the leaves beyond it as boxes
    // (vox_path_tracer.slang). The other hit groups don't read it.
    public float voxel_distance;

    public Block getCurrentPrimitive() {
        return geometry_info[PrimitiveIndex()];
    }

    public VoxMaterial getMaterialForVoxel(uint8_t voxelId) {
        if (!material_info || !palette) {
            return VoxMaterial::diffuse();
        }
        Block currentPrimitive = getCurrentPrimitive();

        uint64_t masked = currentPrimitive.mask & ((uint64_t(1) << voxelId) - 1);
        uint32_t voxelMemoryOffset = countbits(masked);
        uint32_t paletteIndexPacked = material_info[(voxelMemoryOffset + currentPrimitive.material_ptr) / 4];
        uint8_t paletteIndex = (uint8_t)(paletteIndexPacked >> (((voxelMemoryOffset + currentPrimitive.material_ptr) & 3) * 8));

        // min(x, 255) is a NVIDIA workaround.
        return palette[min(paletteIndex, 255)];
    }
}

public float2 intersectAABB(float3 origin, float3 dir, float3 box_min, float3 box_max, out int8_t3 positionDelta) {
    float3 tMin = (box_min - origin) / dir;
    float3 tMax = (box_max - origin) / dir;
    float3 t1 = min(tMin, tMax);
    float3 t2 = max(tMin, tMax);
    float t_min = max(max(t1.x, t1.y), t1.z);
    float t_max = min(min(t2.x, t2.y), t2.z);
    float3 compResult = step(t1.yzx, t1.xyz) * step(t1.zxy, t1.xyz);
    positionDelta = int8_t3(sign(dir) * compResult);
    return float2(t_min, t_max);
}

public uint8_t encode_index(uint8_t3 position) {
    return (position.x << 4) | (position.y << 2) | position.z;
}

/**
  Intersects ray with a unix box with 4x4x4 voxels. A branchless implementation of
  Amanatides, John & Woo, Andrew. (1987). A Fast Voxel Traversal Algorithm for Ray Tracing. Proceedings of EuroGraphics. 87.

  @param(origin): The origin of the ray.
  @param(dir):    The direction of the ray. Does not have to be normalized.
  @param(grid):   The occupancy of the 64 voxels encoded in z-curve order.

  The primary rays' intersection shader (vox_pbr.slang) and the path tracer's
  (vox_path_tracer.slang) both march the voxels with it.
*/
public void dda(float3 origin, float3 dir, uint64_t grid, float scale) {
    dir = ddaSafeDirection(dir);
    // Init phase

    // The initialization phase begins by identifying the voxel in which the ray origin is found. If the ray
    // origin is outside the grid, we find the point in which the ray enters the grid and take the adjacent voxel.
    // The integer variables `position` are initialized to the starting voxel coordinates.

    // We assume that the AABB box is located in 0-1. We extend that to 0-4 so we match our DDAed unit box of 4x4x4.
    int8_t3 positionDelta;
    float2 initialIntersectionT = intersectAABB(origin, dir, float3(0.0, 0.0, 0.0), float3(4.0, 4.0, 4.0), positionDelta);
    if (initialIntersectionT.x >= initialIntersectionT.y) {
        // No intersection
        return;
    }
    if (initialIntersectionT.y <= 0.0) {
        return;
    }

    #ifdef VISUALIZE_BIG_BLOCKS
    if (initialIntersectionT.x >= initialIntersectionT.y) {
        // No intersection
        return;
    }
    if (initialIntersectionT.y <= 0.0) {
        return;
    }
    if (grid != 0) {
        ReportHitWithAMDWorkaround(initialIntersectionT.x, 0, 0xF);
    }
    #endif

    float hitDistance = max(initialIntersectionT.x, RayTMin());
    float3 initialIntersectionPoint = origin + dir * hitDistance;

    int8_t3 position = int8_t3(clamp(int3(floor(initialIntersectionPoint)), 0, 3));

// In  addition, the variables stepX and stepY are initialized to either 1 or -1 indicating whether X and Y
// are incremented or decremented as theray crosses voxel boundaries (this is determined by the sign of the
// x and y components of v)
#define STEP sign(dir)

    // Next, we determine the value of t at which the ray crosses the first vertical voxel boundary and
    // store it in variable tMaxX. We perform a similar computation in y and store the result in tMaxY. The
    // minimum of these two values will indicate how much we can travel along the ray and still remain in the
    // current voxel.

    // Neo's note: Define our ray as v = origin + t * dir, so t = (v - origin) / dir = v / dir - origin / dir.
    // We assign t_coef = 1 / dir and t_bias = origin / dir such that t(v) = v * t_coef - t_bias.
    float3 t_coef = 1.0 / dir;
    float3 t_bias = t_coef * origin;

    float3 tMax = (float3(position) + max(STEP, 0.0)) * t_coef - t_bias;

    // Finally, we compute tDeltaX and tDeltaY. TDeltaX indicates how far along the ray we must move
    // (in units of t) for the horizontal component of such a movement to equal the width of a voxel. Similarly,
    // we store in tDeltaY the amount of movement along the ray which has a vertical component equal to the
    // height of a voxel.
    float3 tDelta = float3(1.0, 1.0, 1.0) * t_coef * STEP;

    // Intersection phase
    uint8_t hitVoxelId = encode_index(position);

    while ((grid & (uint64_t(1) << hitVoxelId)) == 0) {
        float3 compResult = step(tMax.xyz, tMax.zxy) * step(tMax.xyz, tMax.yzx);
        // The axis selected is the one whose tMax was smallest. Either +1 or -1 on that position.
        // 0 on the other two positions.
        positionDelta = int8_t3(STEP * compResult); 
        position += positionDelta;

        // Exit when the step pushed us out of [0,3]^3. Casting to uint8_t maps
        // any negative position (e.g. -1 → 255) above 3, so a single unsigned
        // compare catches both under- and over-flow.
        if (any(uint8_t3(position) > uint8_t(3))) {
            return;
        }
        hitDistance = min(min(tMax.x, tMax.y), tMax.z);
        tMax += tDelta * compResult;

        hitVoxelId = encode_index(position);
    };

    HitAttribute hit;
    hit.voxelId = hitVoxelId;
    hit.setNormal(-positionDelta);
    float realT = hitDistance / scale;

    ReportHitWithAMDWorkaround(realT, 0, hit);
}
