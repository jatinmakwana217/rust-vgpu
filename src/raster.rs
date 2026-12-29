//! Software 3D rasterization pipeline: math types, triangle setup, z-buffer, and PPM output.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    pub fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }

    pub fn normalize(self) -> Self {
        let len = self.dot(self).sqrt();
        if len > 1e-6 {
            Self::new(self.x / len, self.y / len, self.z / len)
        } else {
            self
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Mat4 {
    /// Column-major 4x4 matrix.
    pub m: [[f32; 4]; 4],
}

impl Mat4 {
    pub const fn identity() -> Self {
        Self {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                out[col][row] = (0..4).map(|k| self.m[k][row] * rhs.m[col][k]).sum();
            }
        }
        Self { m: out }
    }

    pub fn transform_point(self, v: Vec3) -> [f32; 4] {
        [
            self.m[0][0] * v.x + self.m[1][0] * v.y + self.m[2][0] * v.z + self.m[3][0],
            self.m[0][1] * v.x + self.m[1][1] * v.y + self.m[2][1] * v.z + self.m[3][1],
            self.m[0][2] * v.x + self.m[1][2] * v.y + self.m[2][2] * v.z + self.m[3][2],
            self.m[0][3] * v.x + self.m[1][3] * v.y + self.m[2][3] * v.z + self.m[3][3],
        ]
    }

    pub fn transform_dir(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0][0] * v.x + self.m[1][0] * v.y + self.m[2][0] * v.z,
            self.m[0][1] * v.x + self.m[1][1] * v.y + self.m[2][1] * v.z,
            self.m[0][2] * v.x + self.m[1][2] * v.y + self.m[2][2] * v.z,
        )
        .normalize()
    }

    pub fn translation(x: f32, y: f32, z: f32) -> Self {
        let mut mat = Self::identity();
        mat.m[3] = [x, y, z, 1.0];
        mat
    }

    pub fn rotate_x(radians: f32) -> Self {
        let (s, c) = radians.sin_cos();
        let mut mat = Self::identity();
        mat.m[1][1] = c;
        mat.m[1][2] = s;
        mat.m[2][1] = -s;
        mat.m[2][2] = c;
        mat
    }

    pub fn rotate_y(radians: f32) -> Self {
        let (s, c) = radians.sin_cos();
        let mut mat = Self::identity();
        mat.m[0][0] = c;
        mat.m[0][2] = -s;
        mat.m[2][0] = s;
        mat.m[2][2] = c;
        mat
    }

    pub fn perspective(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov_y_radians * 0.5).tan();
        let mut out = [[0.0f32; 4]; 4];
        out[0][0] = f / aspect;
        out[1][1] = f;
        out[2][2] = (far + near) / (near - far);
        out[2][3] = -1.0;
        out[3][2] = (2.0 * far * near) / (near - far);
        Self { m: out }
    }

    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = target.sub(eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Self {
            m: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }
}

/// Vertex input to the software graphics pipeline.
#[derive(Debug, Clone, Copy)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub color: [f32; 3],
}

/// Statistics returned by a rasterization draw call.
#[derive(Debug, Default, Clone, Copy)]
pub struct RasterStats {
    pub triangles_submitted: u64,
    pub triangles_drawn: u64,
    pub pixels_shaded: u64,
}

/// Rasterizes an indexed triangle mesh into RGBA8 color and f32 depth slices stored in VRAM.
pub(crate) fn draw_indexed(
    vertices: &[Vertex],
    indices: &[u32],
    mvp: Mat4,
    model: Mat4,
    light_dir: Vec3,
    width: usize,
    height: usize,
    color_bytes: &mut [u8],
    depth_bytes: &mut [u8],
) -> RasterStats {
    let mut stats = RasterStats::default();
    let light = light_dir.normalize();
    let w_f = width as f32;
    let h_f = height as f32;

    for tri in indices.chunks_exact(3) {
        stats.triangles_submitted += 1;
        let v0 = vertices[tri[0] as usize];
        let v1 = vertices[tri[1] as usize];
        let v2 = vertices[tri[2] as usize];

        let c0 = mvp.transform_point(v0.position);
        let c1 = mvp.transform_point(v1.position);
        let c2 = mvp.transform_point(v2.position);

        // Simple near-plane rejection (full clipping can be added later).
        if c0[3] <= 0.001 || c1[3] <= 0.001 || c2[3] <= 0.001 {
            continue;
        }

        let ndc = [
            [c0[0] / c0[3], c0[1] / c0[3], c0[2] / c0[3]],
            [c1[0] / c1[3], c1[1] / c1[3], c1[2] / c1[3]],
            [c2[0] / c2[3], c2[1] / c2[3], c2[2] / c2[3]],
        ];

        // Screen coordinates (flip Y so +Y is up in world space).
        let p0 = [(ndc[0][0] * 0.5 + 0.5) * w_f, (0.5 - ndc[0][1] * 0.5) * h_f, ndc[0][2]];
        let p1 = [(ndc[1][0] * 0.5 + 0.5) * w_f, (0.5 - ndc[1][1] * 0.5) * h_f, ndc[1][2]];
        let p2 = [(ndc[2][0] * 0.5 + 0.5) * w_f, (0.5 - ndc[2][1] * 0.5) * h_f, ndc[2][2]];

        let area = edge(p0, p1, p2);
        // Back-face culling (screen-space Y is flipped, so CCW front faces have negative area).
        if area >= 0.0 {
            continue;
        }
        stats.triangles_drawn += 1;

        let n0 = model.transform_dir(v0.normal);
        let n1 = model.transform_dir(v1.normal);
        let n2 = model.transform_dir(v2.normal);

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
        let max_x = p0[0]
            .max(p1[0])
            .max(p2[0])
            .ceil()
            .min(w_f - 1.0)
            .max(0.0) as usize;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
        let max_y = p0[1]
            .max(p1[1])
            .max(p2[1])
            .ceil()
            .min(h_f - 1.0)
            .max(0.0) as usize;

        let inv_area = 1.0 / area;

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let p = [x as f32 + 0.5, y as f32 + 0.5, 0.0];
                let w0 = edge(p1, p2, p) * inv_area;
                let w1 = edge(p2, p0, p) * inv_area;
                let w2 = edge(p0, p1, p) * inv_area;

                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }

                let depth = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                let pidx = y * width + x;
                let db = pidx * 4;
                let old_depth = f32::from_le_bytes([
                    depth_bytes[db],
                    depth_bytes[db + 1],
                    depth_bytes[db + 2],
                    depth_bytes[db + 3],
                ]);
                if depth >= old_depth {
                    continue;
                }
                depth_bytes[db..db + 4].copy_from_slice(&depth.to_le_bytes());

                // Fragment shader: interpolated normal + Lambertian diffuse + ambient term.
                let nx = w0 * n0.x + w1 * n1.x + w2 * n2.x;
                let ny = w0 * n0.y + w1 * n1.y + w2 * n2.y;
                let nz = w0 * n0.z + w1 * n1.z + w2 * n2.z;
                let normal = Vec3::new(nx, ny, nz).normalize();
                let diffuse = normal.dot(light).max(0.0);
                let shade = 0.22 + 0.78 * diffuse;

                let r = ((w0 * v0.color[0] + w1 * v1.color[0] + w2 * v2.color[0]) * shade)
                    .clamp(0.0, 1.0);
                let g = ((w0 * v0.color[1] + w1 * v1.color[1] + w2 * v2.color[1]) * shade)
                    .clamp(0.0, 1.0);
                let b = ((w0 * v0.color[2] + w1 * v1.color[2] + w2 * v2.color[2]) * shade)
                    .clamp(0.0, 1.0);

                let cb = pidx * 4;
                color_bytes[cb] = (r * 255.0) as u8;
                color_bytes[cb + 1] = (g * 255.0) as u8;
                color_bytes[cb + 2] = (b * 255.0) as u8;
                color_bytes[cb + 3] = 255;
                stats.pixels_shaded += 1;
            }
        }
    }

    stats
}

#[inline]
fn edge(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])
}

/// Builds a unit cube centered at the origin with per-face flat normals and colors.
pub fn unit_cube() -> (Vec<Vertex>, Vec<u32>) {
    let faces: [([Vec3; 4], Vec3, [f32; 3]); 6] = [
        // Front (+Z)
        (
            [
                Vec3::new(-0.5, -0.5, 0.5),
                Vec3::new(0.5, -0.5, 0.5),
                Vec3::new(0.5, 0.5, 0.5),
                Vec3::new(-0.5, 0.5, 0.5),
            ],
            Vec3::new(0.0, 0.0, 1.0),
            [0.25, 0.65, 1.0],
        ),
        // Back (-Z)
        (
            [
                Vec3::new(0.5, -0.5, -0.5),
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(-0.5, 0.5, -0.5),
                Vec3::new(0.5, 0.5, -0.5),
            ],
            Vec3::new(0.0, 0.0, -1.0),
            [0.95, 0.4, 0.35],
        ),
        // Right (+X)
        (
            [
                Vec3::new(0.5, -0.5, 0.5),
                Vec3::new(0.5, -0.5, -0.5),
                Vec3::new(0.5, 0.5, -0.5),
                Vec3::new(0.5, 0.5, 0.5),
            ],
            Vec3::new(1.0, 0.0, 0.0),
            [0.35, 0.9, 0.55],
        ),
        // Left (-X)
        (
            [
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(-0.5, -0.5, 0.5),
                Vec3::new(-0.5, 0.5, 0.5),
                Vec3::new(-0.5, 0.5, -0.5),
            ],
            Vec3::new(-1.0, 0.0, 0.0),
            [0.98, 0.78, 0.25],
        ),
        // Top (+Y)
        (
            [
                Vec3::new(-0.5, 0.5, 0.5),
                Vec3::new(0.5, 0.5, 0.5),
                Vec3::new(0.5, 0.5, -0.5),
                Vec3::new(-0.5, 0.5, -0.5),
            ],
            Vec3::new(0.0, 1.0, 0.0),
            [0.75, 0.48, 0.98],
        ),
        // Bottom (-Y)
        (
            [
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(0.5, -0.5, -0.5),
                Vec3::new(0.5, -0.5, 0.5),
                Vec3::new(-0.5, -0.5, 0.5),
            ],
            Vec3::new(0.0, -1.0, 0.0),
            [0.35, 0.85, 0.9],
        ),
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (i, (corners, normal, color)) in faces.into_iter().enumerate() {
        let base = (i * 4) as u32;
        for pos in corners {
            vertices.push(Vertex {
                position: pos,
                normal,
                color,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

/// Saves an RGBA8 framebuffer as a binary PPM (P6) image.
pub fn write_ppm(path: impl AsRef<Path>, width: usize, height: usize, rgba: &[u8]) -> io::Result<()> {
    let mut file = File::create(path)?;
    writeln!(file, "P6\n{width} {height}\n255")?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for px in rgba.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    file.write_all(&rgb)?;
    Ok(())
}
