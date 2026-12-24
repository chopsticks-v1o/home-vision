// fsr.js - AMD FidelityFX Super Resolution 1.0 (FSR 1) for the browser: EASU upscale + RCAS sharpen,
// written as two WebGL2 passes.
//
// The EASU / RCAS maths below follows AMD's FidelityFX FSR 1.0 reference (ffx_fsr1.h), which is
//   Copyright (c) 2021 Advanced Micro Devices, Inc. - released under the MIT License.
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software
//   and associated documentation files (the "Software"), to deal in the Software without
//   restriction, including without limitation the rights to use, copy, modify, merge, publish,
//   distribute, sublicense, and/or sell copies of the Software ... (full text: MIT License,
//   https://github.com/GPUOpen-Effects/FidelityFX-FSR/blob/master/license.txt).
// This file is a small re-implementation of those two passes (no code copied from AMD's headers
// verbatim; it is a port of the published algorithm), so the MIT notice is kept here.
//
// Note: FSR 2, 3 and 4 need per-pixel motion vectors / depth from a game engine (FSR 3/4: also
// frame generation / vendor SDKs). A web page that only has a finished picture can't feed them,
// so FSR 1 (a pure spatial upscaler) is the one that works here.

const VERT = `#version 300 es
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const EASU = `#version 300 es
precision highp float; precision highp int;
uniform sampler2D uTex;
uniform vec2 uSrcSize;      // source picture, pixels
uniform vec2 uOutSize;      // output, pixels
uniform vec2 uOrigin;       // top-left of the part of the source we show (cover crop), source pixels
uniform vec2 uScale;        // source pixels per output pixel
out vec4 outColor;

vec3 tap(ivec2 p) { return texelFetch(uTex, clamp(p, ivec2(0), ivec2(uSrcSize) - 1), 0).rgb; }
float luma(vec3 c) { return c.b * 0.5 + (c.r * 0.5 + c.g); }

void easuTap(inout vec3 aC, inout float aW, vec2 off, vec2 dir, vec2 len, float lob, float clp, vec3 c) {
  vec2 v = vec2(off.x * dir.x + off.y * dir.y, off.x * -dir.y + off.y * dir.x);
  v *= len;
  float d2 = min(v.x * v.x + v.y * v.y, clp);
  float wB = 0.4 * d2 - 1.0;
  float wA = lob * d2 - 1.0;
  wB *= wB; wA *= wA;
  wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0);
  float w = wB * wA;
  aC += c * w; aW += w;
}
void easuSet(inout vec2 dir, inout float len, vec2 pp, bool biS, bool biT, bool biU, bool biV,
             float lA, float lB, float lC, float lD, float lE) {
  float w = 0.0;
  if (biS) w = (1.0 - pp.x) * (1.0 - pp.y);
  if (biT) w = pp.x * (1.0 - pp.y);
  if (biU) w = (1.0 - pp.x) * pp.y;
  if (biV) w = pp.x * pp.y;
  float dc = lD - lC, cb = lC - lB;
  float lenX = 1.0 / max(max(abs(dc), abs(cb)), 1.0 / 32768.0);
  float dirX = lD - lB;
  dir.x += dirX * w;
  lenX = clamp(abs(dirX) * lenX, 0.0, 1.0); lenX *= lenX;
  len += lenX * w;
  float ec = lE - lC, ca = lC - lA;
  float lenY = 1.0 / max(max(abs(ec), abs(ca)), 1.0 / 32768.0);
  float dirY = lE - lA;
  dir.y += dirY * w;
  lenY = clamp(abs(dirY) * lenY, 0.0, 1.0); lenY *= lenY;
  len += lenY * w;
}
void main() {
  vec2 fragTop = vec2(gl_FragCoord.x, uOutSize.y - gl_FragCoord.y);          // pixel centre, y from the top
  vec2 pp = uOrigin + fragTop * uScale - 0.5;
  vec2 fp = floor(pp);
  pp -= fp;
  ivec2 f0 = ivec2(fp);
  //    b c
  //  e f g h
  //  i j k l
  //    n o
  vec3 b = tap(f0 + ivec2(0, -1)), c = tap(f0 + ivec2(1, -1));
  vec3 e = tap(f0 + ivec2(-1, 0)), f = tap(f0), g = tap(f0 + ivec2(1, 0)), h = tap(f0 + ivec2(2, 0));
  vec3 i = tap(f0 + ivec2(-1, 1)), j = tap(f0 + ivec2(0, 1)), k = tap(f0 + ivec2(1, 1)), l = tap(f0 + ivec2(2, 1));
  vec3 n = tap(f0 + ivec2(0, 2)), o = tap(f0 + ivec2(1, 2));
  float bL = luma(b), cL = luma(c), eL = luma(e), fL = luma(f), gL = luma(g), hL = luma(h);
  float iL = luma(i), jL = luma(j), kL = luma(k), lL = luma(l), nL = luma(n), oL = luma(o);
  vec2 dir = vec2(0.0); float len = 0.0;
  easuSet(dir, len, pp, true, false, false, false, bL, eL, fL, gL, jL);
  easuSet(dir, len, pp, false, true, false, false, cL, fL, gL, hL, kL);
  easuSet(dir, len, pp, false, false, true, false, fL, iL, jL, kL, nL);
  easuSet(dir, len, pp, false, false, false, true, gL, jL, kL, lL, oL);
  vec2 dir2 = dir * dir;
  float dirR = dir2.x + dir2.y;
  bool zro = dirR < (1.0 / 32768.0);
  dirR = inversesqrt(max(dirR, 1e-9));
  dirR = zro ? 1.0 : dirR;
  dir.x = zro ? 1.0 : dir.x;
  dir *= vec2(dirR);
  len = len * 0.5; len *= len;
  float stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
  vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
  float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
  float clp = 1.0 / lob;
  vec3 min4 = min(min(f, g), min(j, k)), max4 = max(max(f, g), max(j, k));
  vec3 aC = vec3(0.0); float aW = 0.0;
  easuTap(aC, aW, vec2( 0.0, -1.0) - pp, dir, len2, lob, clp, b);
  easuTap(aC, aW, vec2( 1.0, -1.0) - pp, dir, len2, lob, clp, c);
  easuTap(aC, aW, vec2(-1.0,  1.0) - pp, dir, len2, lob, clp, i);
  easuTap(aC, aW, vec2( 0.0,  1.0) - pp, dir, len2, lob, clp, j);
  easuTap(aC, aW, vec2( 0.0,  0.0) - pp, dir, len2, lob, clp, f);
  easuTap(aC, aW, vec2(-1.0,  0.0) - pp, dir, len2, lob, clp, e);
  easuTap(aC, aW, vec2( 1.0,  1.0) - pp, dir, len2, lob, clp, k);
  easuTap(aC, aW, vec2( 2.0,  1.0) - pp, dir, len2, lob, clp, l);
  easuTap(aC, aW, vec2( 2.0,  0.0) - pp, dir, len2, lob, clp, h);
  easuTap(aC, aW, vec2( 1.0,  0.0) - pp, dir, len2, lob, clp, g);
  easuTap(aC, aW, vec2( 1.0,  2.0) - pp, dir, len2, lob, clp, o);
  easuTap(aC, aW, vec2( 0.0,  2.0) - pp, dir, len2, lob, clp, n);
  outColor = vec4(clamp(min(max4, max(min4, aC / aW)), 0.0, 1.0), 1.0);
}`;

const RCAS = `#version 300 es
precision highp float; precision highp int;
uniform sampler2D uTex;      // the EASU result (same layout as the screen)
uniform vec2 uOutSize;
uniform float uCon;          // exp2(-sharpness in stops)
out vec4 outColor;
const float LIMIT = 0.25 - (1.0 / 16.0);
vec3 px(ivec2 p) { return texelFetch(uTex, clamp(p, ivec2(0), ivec2(uOutSize) - 1), 0).rgb; }
float luma(vec3 c) { return c.b * 0.5 + (c.r * 0.5 + c.g); }
void main() {
  ivec2 ip = ivec2(gl_FragCoord.xy);
  vec3 b = px(ip + ivec2(0, -1)), d = px(ip + ivec2(-1, 0)), e = px(ip), f = px(ip + ivec2(1, 0)), h = px(ip + ivec2(0, 1));
  float bL = luma(b), dL = luma(d), eL = luma(e), fL = luma(f), hL = luma(h);
  float nz = 0.25 * (bL + dL + fL + hL) - eL;
  float mxL = max(max(max(bL, dL), max(eL, fL)), hL), mnL = min(min(min(bL, dL), min(eL, fL)), hL);
  nz = clamp(abs(nz) / max(mxL - mnL, 1e-5), 0.0, 1.0);
  nz = -0.5 * nz + 1.0;
  vec3 mn4 = min(min(b, d), min(f, h)), mx4 = max(max(b, d), max(f, h));
  vec3 hitMin = mn4 / (4.0 * mx4 + 1e-5);
  vec3 hitMax = (1.0 - mx4) / (4.0 * mn4 - 4.0 - 1e-5);
  vec3 lobeV = max(-hitMin, hitMax);
  float lobe = max(-LIMIT, min(max(max(lobeV.r, lobeV.g), lobeV.b), 0.0)) * uCon;
  lobe *= nz;
  float rcpL = 1.0 / (4.0 * lobe + 1.0);
  outColor = vec4(clamp((lobe * (b + d + h + f) + e) * rcpL, 0.0, 1.0), 1.0);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('FSR shader: ' + gl.getShaderInfoLog(s));
  return s;
}
function program(gl, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VERT));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('FSR link: ' + gl.getProgramInfoLog(p));
  return p;
}

/** Output size: 3840x2160 (4K), or the screen's native size when that is smaller; follows the window's shape. */
export function fsrTargetSize() {
  const dpr = window.devicePixelRatio || 1;
  const [nw, nh] = window.__fsrNative || [screen.width || innerWidth, screen.height || innerHeight];   // (tests can override)
  const nativeW = Math.round(nw * dpr), nativeH = Math.round(nh * dpr);
  const maxW = Math.min(3840, Math.max(nativeW, 1)), maxH = Math.min(2160, Math.max(nativeH, 1));
  const aspect = innerWidth / innerHeight;
  let w = maxW, h = Math.round(w / aspect);
  if (h > maxH) { h = maxH; w = Math.round(h * aspect); }
  return [Math.max(2, w), Math.max(2, h)];
}

export function createFsr() {
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true, antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) return null;
  const easu = program(gl, EASU), rcas = program(gl, RCAS);
  const vao = gl.createVertexArray();
  const mk = () => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); return t; };
  const srcTex = mk(), midTex = mk();
  const fbo = gl.createFramebuffer();
  let midW = 0, midH = 0;
  const U = (p, n) => gl.getUniformLocation(p, n);

  /** Draw `image` (img / canvas / ImageBitmap) upscaled to outW x outH. sharp = 0..1 (1 = sharpest). */
  function render(image, outW, outH, sharp = 0.9) {
    const sw = image.naturalWidth || image.width, sh = image.naturalHeight || image.height;
    if (!sw || !sh) return false;
    if (canvas.width !== outW || canvas.height !== outH) { canvas.width = outW; canvas.height = outH; }
    // "cover" crop of the source so it fills the window shape
    const outAspect = outW / outH, srcAspect = sw / sh;
    let cw = sw, ch = sh;
    if (srcAspect > outAspect) cw = sh * outAspect; else ch = sw / outAspect;
    const ox = (sw - cw) / 2, oy = (sh - ch) / 2;
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    if (midW !== outW || midH !== outH) {
      gl.bindTexture(gl.TEXTURE_2D, midTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, outW, outH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      midW = outW; midH = outH;
    }
    // pass 1: EASU into the middle texture
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, midTex, 0);
    gl.viewport(0, 0, outW, outH);
    gl.useProgram(easu);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(U(easu, 'uTex'), 0);
    gl.uniform2f(U(easu, 'uSrcSize'), sw, sh); gl.uniform2f(U(easu, 'uOutSize'), outW, outH);
    gl.uniform2f(U(easu, 'uOrigin'), ox, oy); gl.uniform2f(U(easu, 'uScale'), cw / outW, ch / outH);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // pass 2: RCAS to the screen canvas
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, outW, outH);
    gl.useProgram(rcas);
    gl.bindTexture(gl.TEXTURE_2D, midTex);
    gl.uniform1i(U(rcas, 'uTex'), 0);
    gl.uniform2f(U(rcas, 'uOutSize'), outW, outH);
    gl.uniform1f(U(rcas, 'uCon'), Math.pow(2, -(1 - sharp) * 2));      // 0 stops = sharpest, 2 stops = soft
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return true;
  }
  function dispose() { gl.getExtension('WEBGL_lose_context')?.loseContext(); }
  return { canvas, render, dispose };
}
