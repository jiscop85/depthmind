"use strict";
// Point cloud viewer in WebGL 2 without a library.
// First pass: points with their depth. Second pass: small gaps are closed, and eye-dome lighting darkens a pixel
// when its neighbours are closer, so that edges and shapes become visible without any light source or normals.
const VERTEX = `#version 300 es
in vec3 a; in vec3 c; uniform mat4 m; uniform float size, sweep; out vec3 v;
vec3 warm(float x) { x = clamp(x, 0., 1.); return clamp(vec3(1.6 - abs(x - .9) * 2.6, 1.55 - abs(x - .5) * 3., 1.5 - abs(x - .12) * 2.6), 0., 1.); }
uniform vec2 span;
void main() {
  gl_Position = m * vec4(a, 1.); gl_PointSize = clamp(size * a.z / gl_Position.w, 1.5, 12.); // every point covers its own pixel of the photo
 
  float near = (1. / a.z - 1. / span.y) / (1. / span.x - 1. / span.y), edge = smoothstep(0., .06, sweep * 1.12 - near - .06);
  v = mix(warm(near), c, edge) + .5 * edge * (1. - edge) * 4. * vec3(.18, .84, .93);
}`;
const POINT = `#version 300 es
precision highp float; in vec3 v; out vec4 o; void main() { vec2 p = gl_PointCoord - .5; if (dot(p, p) > .27) discard; o = vec4(v, 1.); }`;
const SCREEN = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4. - 1., 0., 1.); }`;
const SHADE = `#version 300 es
precision highp float; uniform sampler2D colour, depth; uniform float n, f; out vec4 o;
float far(ivec2 p) { float d = texelFetch(depth, clamp(p, ivec2(0), textureSize(depth, 0) - 1), 0).r; return d >= 1. ? 0. : log2(2. * f * n / (f + n - (2. * d - 1.) * (f - n))); }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy), q = p; float here = far(p);
  if (here == 0.) { float best = 1e9, hits = 0.; for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) { float d = far(p + ivec2(x, y)); if (d != 0.) { hits++; if (d < best) { best = d; q = p + ivec2(x, y); } } }
    if (hits < 9.) { vec2 u = gl_FragCoord.xy / vec2(textureSize(depth, 0)) - .5; o = vec4(mix(vec3(.045, .115, .205), vec3(.02, .05, .1), smoothstep(.1, .75, length(u))), 1.); return; } here = best; }
  float shade = 0.; for (int k = 0; k < 8; k++) { float t = float(k) * .7854; for (float r = 1.5; r < 4.; r += 2.) { float d = far(q + ivec2(round(vec2(cos(t), sin(t)) * r))); shade += d == 0. ? 0. : max(0., here - d); } }
  o = vec4(texelFetch(colour, q, 0).rgb * exp(-min(shade, .5) * 9. / 2.), 1.);
}`;
const LINE_V = `#version 300 es
in vec3 a; uniform mat4 m; void main() { gl_Position = m * vec4(a, 1.); }`;
const LINE_F = `#version 300 es
precision mediump float; out vec4 o; void main() { o = vec4(.18, .84, .93, 1.); }`;

class CloudView {
  constructor(canvas) {
    this.c = canvas; this.n = 0; this.yaw = 0; this.pitch = 0; this.zoom = 1; this.sweep = 1; this.touched = true;
    const gl = this.gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true }); if (!gl) return;
    const program = (v, f) => {
      const p = gl.createProgram();
      for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); gl.attachShader(p, x); }
      gl.linkProgram(p); return p;
    };
    this.points = program(VERTEX, POINT); this.shade = program(SCREEN, SHADE); this.lines = program(LINE_V, LINE_F);
    [this.a, this.b, this.l] = [1, 2, 3].map(() => gl.createBuffer()); this.screen = gl.createVertexArray(); this.vao = gl.createVertexArray(); this.lao = gl.createVertexArray();
    this.colour = gl.createTexture(); this.depth = gl.createTexture(); this.frame = gl.createFramebuffer();
    const touches = new Map(); let gap = 0;
    canvas.addEventListener("pointerdown", e => { this.touched = true; canvas.setPointerCapture(e.pointerId); touches.set(e.pointerId, [e.clientX, e.clientY]); });
    canvas.addEventListener("pointermove", e => {
      const old = touches.get(e.pointerId); if (!old) return;
      if (touches.size === 1) { this.yaw += (e.clientX - old[0]) * .006; this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (e.clientY - old[1]) * .006)); }
      touches.set(e.pointerId, [e.clientX, e.clientY]);
      if (touches.size === 2) { const [q, r] = [...touches.values()], d = Math.hypot(q[0] - r[0], q[1] - r[1]); if (gap) this.zoom *= gap / d; gap = d; }
      this.draw();
    });
    for (const t of ["pointerup", "pointercancel"]) canvas.addEventListener(t, e => { touches.delete(e.pointerId); gap = 0; });
    canvas.addEventListener("wheel", e => { e.preventDefault(); this.touched = true; this.zoom = Math.max(.15, Math.min(4, this.zoom * Math.exp(e.deltaY * .001))); this.draw(); }, { passive: false });
    canvas.addEventListener("keydown", e => {
      const k = { ArrowLeft: [-.08, 0], ArrowRight: [.08, 0], ArrowUp: [0, -.08], ArrowDown: [0, .08] }[e.key];
      if (k) { this.yaw += k[0]; this.pitch += k[1]; } else if (e.key === "+") this.zoom *= .9; else if (e.key === "-") this.zoom *= 1.1; else return;
      e.preventDefault(); this.touched = true; this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  load(buffer, map) {
    const gl = this.gl; if (!gl) return;
    const n = this.n = new Uint32Array(buffer, 0, 1)[0];
    const attach = (vao, program, name, buffer, data, type, norm) => {
      const at = gl.getAttribLocation(program, name); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 3, type, norm, 0, 0);
    };
    attach(this.vao, this.points, "a", this.a, new Float32Array(buffer, 4, 3 * n), gl.FLOAT, false);
    attach(this.vao, this.points, "c", this.b, new Uint8Array(buffer, 4 + 12 * n, 3 * n), gl.UNSIGNED_BYTE, true);
    const s = .05 * map.near, w = s * .5 / map.focal, h = w * map.size[1] / map.size[0], corner = [[-w, -h], [w, -h], [w, h], [-w, h]], out = [];
    for (const { centre, turn } of map.views) { // the place of every photo as a small pyramid
      const at = p => centre.map((c, i) => c + turn[0][i] * p[0] + turn[1][i] * p[1] + turn[2][i] * p[2]);
      corner.forEach((p, i) => { const q = corner[(i + 1) % 4]; out.push(...centre, ...at([...p, s]), ...at([...p, s]), ...at([...q, s])); });
    }
    this.views = map.views; this.step = Math.ceil(Math.sqrt(map.coverage * map.size[0] * map.size[1] / 4e5)) / map.size[0]; attach(this.lao, this.lines, "a", this.l, new Float32Array(out), gl.FLOAT, false);
    this.span = [map.near, map.far]; this.middle = Math.sqrt(map.near * map.far); this.focal = map.focal; this.start();
  }
  start() { // colours of depth turn into the photo while the view moves gently, until somebody takes over
    this.yaw = this.pitch = 0; this.zoom = 1; this.touched = false; const mine = this.run = {}, t0 = performance.now(), still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (still) { this.sweep = 1; this.touched = true; return this.pose(1.2); }
    const step = now => { if (this.run !== mine) return; const t = (now - t0) / 1000; this.sweep = Math.min(1, Math.max(0, (t - .5) / 1.6)); if (this.touched) { if (this.sweep < 1) { this.draw(); requestAnimationFrame(step); } return; } if (this.c.offsetParent) this.pose(t); requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }
  pose(t) { const ease = Math.min(1, t / 2) ** 2; this.yaw = .3 * ease * Math.sin(t * .55); this.pitch = .1 * ease * (1 - Math.cos(t * .4)); this.zoom = 1 + .14 * ease; this.draw(); }
  draw() {
    const gl = this.gl; if (!gl || !this.n || !this.c.clientWidth) return;
    const r = Math.min(devicePixelRatio, 2), w = Math.round(this.c.clientWidth * r), h = Math.round(this.c.clientHeight * r);
    if (this.c.width !== w || this.c.height !== h || !this.ready) {
      this.c.width = w; this.c.height = h; this.ready = true;
      for (const [t, inner, format, type] of [[this.colour, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE], [this.depth, gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT]]) {
        gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, format, type, null);
        for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.colour, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.depth, 0);
    }
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cx = Math.cos(this.pitch), sx = Math.sin(this.pitch), m = this.middle, d = m * this.zoom;
    // Turn around the point at the middle distance, then look from distance d. y points down in the data, up on the screen.
    const R = [cy, 0, sy, sx * sy, cx, -sx * cy, -cx * sy, sx, cx * cy], t = [-R[2] * m, -R[5] * m, -R[8] * m + d];
    const f = 2 * this.focal, a = w / h, n = d * .02, q = d * 40, A = (q + n) / (q - n), B = -2 * q * n / (q - n), M = new Float32Array(16);
    for (let j = 0; j < 4; j++) { const c = j < 3 ? [R[j], R[3 + j], R[6 + j]] : t; M[4 * j] = f * c[0]; M[4 * j + 1] = -f * a * c[1]; M[4 * j + 2] = A * c[2] + (j === 3 ? B : 0); M[4 * j + 3] = c[2]; }
    const at = (p, k) => gl.getUniformLocation(p, k);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame); gl.viewport(0, 0, w, h); gl.enable(gl.DEPTH_TEST); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.points); gl.bindVertexArray(this.vao); gl.uniformMatrix4fv(at(this.points, "m"), false, M); gl.uniform1f(at(this.points, "size"), 1.9 * w * this.step); gl.uniform1f(at(this.points, "sweep"), this.sweep); gl.uniform2f(at(this.points, "span"), ...this.span);
    gl.drawArrays(gl.POINTS, 0, this.n);
    gl.useProgram(this.lines); gl.bindVertexArray(this.lao); gl.uniformMatrix4fv(at(this.lines, "m"), false, M);
    this.views.forEach(({ centre: c }, i) => { if (M[3] * c[0] + M[7] * c[1] + M[11] * c[2] + M[15] > .25 * d) gl.drawArrays(gl.LINES, 16 * i, 16); }); // not those right in front of the eye
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.disable(gl.DEPTH_TEST); gl.useProgram(this.shade); gl.bindVertexArray(this.screen);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.colour); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.depth); gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(at(this.shade, "colour"), 0); gl.uniform1i(at(this.shade, "depth"), 1); gl.uniform1f(at(this.shade, "n"), n); gl.uniform1f(at(this.shade, "f"), q); gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
