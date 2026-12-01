import pbr_common;
import vox_common;



[shader("closesthit")]
void closestHitShader(
    uniform VoxModelParams model,
    in HitAttribute hitAttr,
) {
    VoxMaterial mat = model.getMaterialForVoxel(hitAttr.voxelId);                          // Color + PBR material in one fetch
    float4 color = mat.albedo();                                                           // Colors sampled from the palette are sRGB

    // Calculate the diffuse albedo.
    // When metalness = 1.0, store (0.0, 0.0, 0.0). For metal, the entire transmitted fraction is absorbed,
    // meaning that there's no diffuse reflection for metals. Setting diffuse albedo = 0 clears the diffuse
    // contribution.
    params.gbuffer.albedoLinear[DispatchRaysIndex().xy].xyz = color.xyz;
    params.gbuffer.albedoUint[DispatchRaysIndex().xy].w = 0; // miss shader index for the shadow pass

    params.gbuffer.specularAlbedo[DispatchRaysIndex().xy] = float4(0.0, 0.0, 0.0, 0.0);

    // Directly-visible emissive surfaces
    if (mat.emission > 0.0) {
        params.outputTexture[DispatchRaysIndex().xy] = float4(color.xyz * mat.emission, 1.0);
    }

    // The face the ray entered is whichever axis the dda last stepped across;
    // the normal points opposite the ray direction on that axis.
    float3 normal = float3(hitAttr.getNormal());

    // Transform to world space
    float3x4 o2w = ObjectToWorld3x4();
    float3 worldNormal = normalize(mul(float3x3(o2w[0].xyz, o2w[1].xyz, o2w[2].xyz), normal));
    params.gbuffer.normalTexture[DispatchRaysIndex().xy] = float4(worldNormal, 1.0);

    // Encode reverse-infinite-Z hardware depth: `near / linearViewZ`, where
    // linearViewZ is the perpendicular distance from the camera plane to the
    // hit (ray length × cos(angle_from_forward)). Sky/UI write 0 = infinity.
    float3 dirCam = params.uniforms.primaryRayDirCameraSpace(DispatchRaysIndex().xy, DispatchRaysDimensions().xy);
    float linearViewZ = RayTCurrent() * -dirCam.z;
    params.gbuffer.depthTexture[DispatchRaysIndex().xy] = params.uniforms.near / linearViewZ;

    // Screen-space motion vector: take the object-space hit point, transform
    // it through the instance's previous-frame world-from-object matrix, then
    // project through last frame's camera. This captures both camera motion
    // and per-object motion for moving instances.
    float3 objectHit = ObjectRayOrigin() + ObjectRayDirection() * RayTCurrent();
    uint2 screenSize = DispatchRaysDimensions().xy;
    float2 prevPixel = params.prevPixelFromObjectHit(objectHit, InstanceIndex(), screenSize);
    // Subtract jitter: the jittered ray sampled the world at sub-pixel
    // p - jitter in unjittered NDC, so the un-jittered current projection
    // of this hit is p - jitter. DLSS expects MV in unjittered grid.
    float2 currPixel = float2(DispatchRaysIndex().xy) - float2(params.uniforms.jitter_x, params.uniforms.jitter_y);
    params.gbuffer.motionVectorTexture[DispatchRaysIndex().xy] = prevPixel - currPixel;
}

[shader("intersection")]
void intersectionShader(
    uniform VoxModelParams params,
) {
    Block block = params.getCurrentPrimitive();

    // Object-space leaf corner is block.coords * unit_size. Map ray into
    // voxel-space ([0,4]^3 with unit-sized cells) by subtracting the leaf
    // corner and dividing by unit_size. Both origin offset and direction
    // are scaled by 1/unit_size, so dda's t parameter equals object-space t.
    float inv_unit = 1.0 / params.unit_size;
    dda(
        (ObjectRayOrigin() - float3(block.coords) * params.unit_size) * inv_unit,
        ObjectRayDirection() * inv_unit,
        block.mask,
        1.0
    );
}
