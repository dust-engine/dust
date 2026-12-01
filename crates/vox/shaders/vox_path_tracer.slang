import vox_common;
import path_tracer_common;

// The path tracer's rays see a leaf in one of two ways. A leaf that a ray
// enters before the hit record's `voxel_distance` is marched voxel by voxel,
// as the primary rays march it (`dda`). A leaf beyond that is its box, without
// the 4x4x4 voxels in it: the box test costs far less than the march. The
// radiance cache's paths march the leaves within 0.5 units, and the reference
// and the direct light march them all (`PathTracerPass::exact_distance`).
//
// A ray hits a box where it enters it, on the face it enters through, and
// passes through a box it starts in. The closest-hit shader gives the box the
// average material of the leaf's voxels.
//
// The boxes block more light than the voxels. Seen as boxes everywhere, even
// with the true material at every hit, the castle came out 19% darker than
// with the voxels, and the emissive room 12% brighter. Most of that error is
// in short rays: with voxels within 0.5 units, the mean error of 32x32-pixel
// blocks against the reference was 1.2% in the castle and 2.1% in the emissive
// room, and marching to 4 units only brought it to 1.1% and 1.6%. Voxels
// everywhere gave 0.1% and 0.5%, the noise of the measurement.

// The hit kind of a box. `dda` reports a voxel as kind 0.
static const uint kHitBox = 1;

[shader("intersection")]
void intersectionShader(uniform VoxModelParams model) {
    Block block = model.getCurrentPrimitive();
    // Voxel space, as the primary rays' intersection shader maps the ray: the
    // leaf is [0, 4]^3, and t stays the object-space t.
    float invUnit = 1.0 / model.unit_size;
    float3 origin = (ObjectRayOrigin() - float3(block.coords) * model.unit_size) * invUnit;
    float3 dir = ddaSafeDirection(ObjectRayDirection()) * invUnit;
    float3 t0 = (0.0 - origin) / dir;
    float3 t1 = (4.0 - origin) / dir;
    float3 tNear = min(t0, t1);
    float3 tFar = max(t0, t1);
    float tEnter = max(max(tNear.x, tNear.y), tNear.z);
    float tExit = min(min(tFar.x, tFar.y), tFar.z);
    if (tEnter >= tExit || tExit <= RayTMin()) {
        return;
    }
    if (tEnter < model.voxel_distance) {
        dda(origin, dir, block.mask, 1.0);
        return;
    }
    if (tEnter < RayTMin()) {
        return;
    }
    // The face it enters through is on the axis whose near plane it crosses
    // last; the normal points back along the ray on that axis.
    float3 entered = step(tNear.yzx, tNear) * step(tNear.zxy, tNear);
    HitAttribute hit;
    hit.voxelId = 0;
    hit.setNormal(int8_t3(-sign(dir) * entered));
    ReportHitWithAMDWorkaround(tEnter, kHitBox, hit);
}

// The surface as the path tracer sees it: a Lambertian surface that may emit.
// A voxel has its own material, and a box the average of its leaf's voxels.
[shader("closesthit")]
void closestHitShader(
    uniform VoxModelParams model,
    inout PathTracerPayload payload,
    in HitAttribute hitAttr,
) {
    float3 color; // sRGB-encoded
    float3 emission;
    if (HitKind() == kHitBox) {
        Block block = model.getCurrentPrimitive();
        color = float3(bit_cast<uint8_t4>(block.average_albedo).rgb) / 255.0;
        // The voxels' emission as the primary rays output it, averaged, in
        // RGB9E5: each 9-bit mantissa times 2^(exponent - 15 - 9).
        uint packed = block.average_emission;
        emission = float3(packed & 0x1FFu, (packed >> 9) & 0x1FFu, (packed >> 18) & 0x1FFu)
                 * exp2(float(int(packed >> 27) - 24));
    } else {
        VoxMaterial mat = model.getMaterialForVoxel(hitAttr.voxelId);
        color = mat.albedo().rgb;
        // As the primary rays output it.
        emission = color * mat.emission;
    }

    float3x4 o2w = ObjectToWorld3x4();
    float3x3 rotation = float3x3(o2w[0].xyz, o2w[1].xyz, o2w[2].xyz);

    payload.hitT = RayTCurrent();
    payload.normal = normalize(mul(rotation, float3(hitAttr.getNormal())));
    payload.albedo = select(color <= 0.04045, color / 12.92, pow((color + 0.055) / 1.055, 2.4));
    payload.emission = emission;
}
