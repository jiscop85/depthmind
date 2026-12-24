"use strict";
// Point cloud viewer: drag to turn, wheel or pinch to come closer. About 100 lines instead of a 3D library.
class CloudView {
  constructor(canvas) {
    this.c = canvas; this.gl = canvas.getContext("webgl", { antialias: true }); this.n = 0; this.yaw = 0; this.pitch = 0; this.zoom = 1;
    const gl = this.gl; if (!gl) return;
    const shader = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const p = this.p = gl.createProgram();
    gl.attachShader(p, shader(gl.VERTEX_SHADER, `attribute vec3 a; attribute vec3 c; uniform mat4 m; uniform float s; varying vec3 v;
      void main() { gl_Position = m * vec4(a, 1.0); gl_PointSize = clamp(s / gl_Position.w, 1.0, 9.0); v = c; }`));
    gl.attachShader(p, shader(gl.FRAGMENT_SHADER, "precision mediump float; varying vec3 v; void main() { gl_FragColor = vec4(v, 1.0); }"));
    gl.linkProgram(p); gl.useProgram(p); gl.enable(gl.DEPTH_TEST);
    this.a = gl.createBuffer(); this.b = gl.createBuffer();
    const touches = new Map(); let gap = 0;
    canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId); touches.set(e.pointerId, [e.clientX, e.clientY]); });
    canvas.addEventListener("pointermove", e => {
      const old = touches.get(e.pointerId); if (!old) return;
      if (touches.size === 1) { this.yaw += (e.clientX - old[0]) * .006; this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (e.clientY - old[1]) * .006)); }
      touches.set(e.pointerId, [e.clientX, e.clientY]);
      if (touches.size === 2) { const [q, r] = [...touches.values()], d = Math.hypot(q[0] - r[0], q[1] - r[1]); if (gap) this.zoom *= gap / d; gap = d; }
      this.draw();
    });
    for (const t of ["pointerup", "pointercancel"]) canvas.addEventListener(t, e => { touches.delete(e.pointerId); gap = 0; });
    canvas.addEventListener("wheel", e => { e.preventDefault(); this.zoom = Math.max(.15, Math.min(4, this.zoom * Math.exp(e.deltaY * .001))); this.draw(); }, { passive: false });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  load(buffer, near, far, focal) {
    const gl = this.gl; if (!gl) return;
    const n = this.n = new Uint32Array(buffer, 0, 1)[0];
    gl.bindBuffer(gl.ARRAY_BUFFER, this.a); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(buffer, 4, 3 * n), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.b); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(buffer, 4 + 12 * n, 3 * n), gl.STATIC_DRAW);
    this.middle = Math.sqrt(near * far); this.focal = focal; this.yaw = .25; this.pitch = -.12; this.zoom = 1; this.draw();
  }
  draw() {
    const gl = this.gl; if (!gl || !this.n) return;
    const r = Math.min(devicePixelRatio, 2), w = this.c.width = this.c.clientWidth * r, h = this.c.height = this.c.clientHeight * r;
    gl.viewport(0, 0, w, h); gl.clearColor(.027, .07, .133, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cx = Math.cos(this.pitch), sx = Math.sin(this.pitch), m = this.middle, d = m * this.zoom;
    // Turn around the point at the middle distance, then look from distance d. y points down in the data, up on the screen.
    const R = [cy, 0, sy, sx * sy, cx, -sx * cy, -cx * sy, sx, cx * cy], t = [-R[2] * m, -R[5] * m, -R[8] * m + d];
    const f = 2 * this.focal, a = w / h, n = d * .02, q = d * 40, A = (q + n) / (q - n), B = -2 * q * n / (q - n), M = new Float32Array(16);
    for (let j = 0; j < 4; j++) {
      const c = j < 3 ? [R[j], R[3 + j], R[6 + j]] : t;
      M[4 * j] = f * c[0]; M[4 * j + 1] = -f * a * c[1]; M[4 * j + 2] = A * c[2] + (j === 3 ? B : 0); M[4 * j + 3] = c[2];
    }
    gl.uniformMatrix4fv(gl.getUniformLocation(this.p, "m"), false, M); gl.uniform1f(gl.getUniformLocation(this.p, "s"), w * .0042 * m);
    const bind = (name, buffer, type, norm) => { const l = gl.getAttribLocation(this.p, name); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, type, norm, 0, 0); };
    bind("a", this.a, gl.FLOAT, false); bind("c", this.b, gl.UNSIGNED_BYTE, true);
    gl.drawArrays(gl.POINTS, 0, this.n);
  }
}
