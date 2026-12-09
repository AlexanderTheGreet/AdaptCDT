//! `disp_mask` support (ENGINE_SPEC §3.5): distance to Lock edges + smoothstep.
//!
//! Distances are measured against *all* Lock edges of the mesh (not just the current
//! face's) through a spatial hash. This guarantees that two faces touching at the same
//! 3D point always compute the same mask there, which keeps the displaced mesh watertight.

use glam::DVec3;
use std::collections::HashMap;

pub struct LockGrid {
    segs: Vec<(DVec3, DVec3)>,
    cells: HashMap<(i32, i32, i32), Vec<u32>>,
    cell: f64,
    falloff: f64,
}

#[inline]
fn seg_dist(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p - (a + ab * t)).length()
}

#[inline]
pub fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    if e1 <= e0 {
        return if x > e0 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl LockGrid {
    pub fn new(segs: Vec<(DVec3, DVec3)>, falloff_m: f64) -> Self {
        let falloff = falloff_m.max(0.0);
        // cell = 2 * radius; segments are sampled every cell/2 so a 3x3x3 neighbourhood suffices.
        let cell = 2.0 * falloff.max(1e-4);
        let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
        let key = |p: DVec3| ((p.x / cell).floor() as i32, (p.y / cell).floor() as i32, (p.z / cell).floor() as i32);
        for (i, (a, b)) in segs.iter().enumerate() {
            let len = (*b - *a).length();
            let steps = ((len / (cell * 0.5)).ceil() as usize).max(1);
            for s in 0..=steps {
                let p = a.lerp(*b, s as f64 / steps as f64);
                let v = cells.entry(key(p)).or_default();
                if v.last() != Some(&(i as u32)) {
                    v.push(i as u32);
                }
            }
        }
        Self { segs, cells, cell, falloff }
    }

    pub fn is_empty(&self) -> bool {
        self.segs.is_empty()
    }

    /// Distance to the nearest Lock edge, `f64::INFINITY` if none within the falloff radius.
    pub fn distance(&self, p: DVec3) -> f64 {
        let c = ((p.x / self.cell).floor() as i32, (p.y / self.cell).floor() as i32, (p.z / self.cell).floor() as i32);
        let mut best = f64::INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(v) = self.cells.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) {
                        for &i in v {
                            let (a, b) = self.segs[i as usize];
                            best = best.min(seg_dist(p, a, b));
                        }
                    }
                }
            }
        }
        best
    }

    /// `smoothstep(0, falloff, d_lock)`; 1.0 when no lock edge is near.
    pub fn mask(&self, p: DVec3) -> f32 {
        if self.segs.is_empty() {
            return 1.0;
        }
        let d = self.distance(p);
        if !d.is_finite() {
            return 1.0;
        }
        smoothstep(0.0, self.falloff, d) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_ramps_from_lock_edge() {
        let g = LockGrid::new(vec![(DVec3::ZERO, DVec3::new(10.0, 0.0, 0.0))], 0.1);
        assert!(g.mask(DVec3::new(5.0, 0.0, 0.0)) < 1e-6);
        assert!((g.mask(DVec3::new(5.0, 0.05, 0.0)) - 0.5).abs() < 1e-6);
        assert_eq!(g.mask(DVec3::new(5.0, 0.2, 0.0)), 1.0);
        assert_eq!(g.mask(DVec3::new(5.0, 3.0, 0.0)), 1.0);
    }

    #[test]
    fn no_locks_means_full_displacement() {
        assert_eq!(LockGrid::new(vec![], 0.1).mask(DVec3::ZERO), 1.0);
    }
}
