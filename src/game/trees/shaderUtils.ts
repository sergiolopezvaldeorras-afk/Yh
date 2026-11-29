import * as THREE from 'three';

export interface TreeEnvUniforms {
  uTime: { value: number };
  uSunDir: { value: THREE.Vector3 };
  uSunColor: { value: THREE.Color };
  uHazeHorizon: { value: THREE.Color };
  uHazeZenith: { value: THREE.Color };
  uCamPos: { value: THREE.Vector3 };
}

export function createDefaultTreeEnvUniforms(sunDirection: THREE.Vector3): TreeEnvUniforms {
  return {
    uTime: { value: 0 },
    uSunDir: { value: sunDirection.clone().normalize() },
    uSunColor: { value: new THREE.Color(0xffca86) },
    uHazeHorizon: { value: new THREE.Color(0xdcc0a0) },
    uHazeZenith: { value: new THREE.Color(0x6c9bd2) },
    uCamPos: { value: new THREE.Vector3(-21, 4, -4) },
  };
}

/**
 * Shared GLSL Exponential Height Aerial Perspective (Rayleigh + Mie sun in-scattering),
 * synchronized 1:1 with alpine terrain & meadow grass in environment.ts.
 * Expects `vEnvWorldPos`, `uCamPos`, `uSunDir`, `uSunColor`, `uHazeHorizon`, `uHazeZenith`.
 */
export const TREE_AERIAL_FOG_FRAGMENT_GLSL = /* glsl */ `
{
  vec3 toFrag = vEnvWorldPos - uCamPos;
  float dist2 = dot(toFrag, toFrag);
  if (dist2 > 13924.0) {
    float dist = sqrt(dist2);
    vec3 viewRay = toFrag / dist;

    float effDist = dist - 118.0;
    float heightAtten = exp(-max(0.0, vEnvWorldPos.y) * 0.032);
    float valleyMist = 1.0 - exp(-effDist * 0.00098 * (0.45 + 0.55 * heightAtten));
    float ridgeHaze = smoothstep(175.0, 385.0, dist) * 0.13;
    float fogAmt = clamp(max(valleyMist, ridgeHaze), 0.0, 0.24);

    float sunAlign = max(dot(viewRay, normalize(uSunDir)), 0.0);
    float mie = pow(sunAlign, 5.5) * 0.22 + pow(sunAlign, 18.0) * 0.13;
    float elevMix = clamp(vEnvWorldPos.y / 52.0, 0.0, 1.0);
    vec3 rayleighCol = mix(uHazeHorizon, uHazeZenith, elevMix * 0.58);
    vec3 scatterCol = mix(rayleighCol, uSunColor * 1.05, clamp(mie, 0.0, 0.52));

    gl_FragColor.rgb = mix(gl_FragColor.rgb, scatterCol, fogAmt);
  }
}
`;

/**
 * Injects world-position varying + aerial fog into standard/physical materials
 * (moss, fungi, twigs, buds, peeling bark) with full `#ifdef USE_INSTANCING` support.
 */
export function applyTreeAerialFog(
  mat: THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial,
  shared: TreeEnvUniforms,
  cacheKey: string,
  _extraFragmentLodBias = false,
): void {
  const prevCompile = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    if (prevCompile) prevCompile.call(mat, shader, renderer);
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uSunColor = shared.uSunColor;
    shader.uniforms.uHazeHorizon = shared.uHazeHorizon;
    shader.uniforms.uHazeZenith = shared.uHazeZenith;
    shader.uniforms.uCamPos = shared.uCamPos;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vEnvWorldPos;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vec4 _envWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          _envWp = instanceMatrix * _envWp;
        #endif
        vEnvWorldPos = (modelMatrix * _envWp).xyz;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uHazeHorizon;
        uniform vec3 uHazeZenith;
        uniform vec3 uCamPos;
        varying vec3 vEnvWorldPos;`,
      )
      .replace('#include <fog_fragment>', TREE_AERIAL_FOG_FRAGMENT_GLSL);
  };
  mat.customProgramCacheKey = () => cacheKey;
}
