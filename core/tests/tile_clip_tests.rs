//! End-to-end tile construction -> contour extraction -> clipping -> planar
//! reprojection. Not yet the public process_mesh / Blender integration path.
use adaptcdt_core::contours::build_contours;
use adaptcdt_core::image_analysis::Gray;
use adaptcdt_core::qem_tile::{build_tile,Tile,TileOptions};
use adaptcdt_core::tile_clip::{clip_tile,ClipLimits,ClipOutput};
use adaptcdt_core::topology::{build_edge_map,classify_edges,merge_coplanar_regions,EdgeMap,Tri};
use glam::{DVec2,DVec3};
use std::collections::BTreeMap;

fn quad(x0:f64,x1:f64,y0:f64,y1:f64,offset:DVec2,mat:u16) -> [Tri;2] {
    let p=[DVec3::new(x0,y0,2.0),DVec3::new(x1,y0,2.0),DVec3::new(x1,y1,2.0),DVec3::new(x0,y1,2.0)];
    let uv=p.map(|p|DVec2::new(p.x,p.y)+offset);
    let make=|i:[usize;3]|Tri { p:i.map(|j|p[j]),uv:i.map(|j|uv[j]),n:[DVec3::Z;3],
        eps:[0.002;3],mat,face_n:DVec3::Z,degenerate:false };
    [make([0,1,2]),make([0,2,3])]
}
fn edges(t:&[Tri])->EdgeMap {
    let mut e=build_edge_map(t);classify_edges(&mut e,45.0);e
}
fn qem_tile()->Tile {
    let n=24;
    let img=Gray::new(n,n,(0..n*n).map(|i|if i%n==7 || i%n==8 {0.0} else {1.0}).collect());
    let tile=build_tile(&img,TileOptions { grid:24,uv_scale_m:1.0,height_m:0.1,
        epsilon_m:0.002,target_detail_m:0.005,triangle_budget:None }).unwrap();
    assert!(tile.triangles.len()>2 && tile.triangles.len()<2*24*24);
    tile
}
fn window(offset:DVec2)->Vec<Tri> {
    let xs=[-2.4,-1.7,-1.1,-0.4];
    let ys=[-1.6,-0.9,-0.3,0.4];
    let mut tris=Vec::new();
    for y in 0..3 { for x in 0..3 {
        if x==1 && y==1 { continue; }
        tris.extend(quad(xs[x],xs[x+1],ys[y],ys[y+1],offset,7));
    }}
    tris
}

fn assert_conforming(out:&ClipOutput,em:&EdgeMap,expected:f64) {
    type Key=(i64,i64);
    let key=|v:DVec2|((v.x*1e8).round() as i64,(v.y*1e8).round() as i64);
    let mut counts=BTreeMap::<(Key,Key),(usize,bool)>::new();
    let mut area=0.0;
    let mut boundary_hits=0;
    for t in &out.triangles {
        let [a,b,c]=t.vertices.each_ref().map(|v|v.pos);
        let cross=(b-a).cross(c-a);
        assert!(cross.z>0.0);
        area+=cross.z*0.5;
        for v in &t.vertices {
            assert_eq!(v.pos.z,2.0);
            for h in &v.boundary {
                assert!((0.0..=1.0).contains(&h.t));
                let e=&em.edges[h.edge];
                assert!((v.pos-e.a.lerp(e.b,h.t)).length()<1e-7);
                boundary_hits+=1;
            }
        }
        for i in 0..3 {
            let (a,b)=(&t.vertices[i],&t.vertices[(i+1)%3]);
            let (ka,kb)=(key(a.uv),key(b.uv));
            assert_ne!(ka,kb,"collapsed edge");
            let pair=if ka<kb {(ka,kb)} else {(kb,ka)};
            let on_boundary=a.boundary.iter().any(|h|b.boundary.iter().any(|j|j.edge==h.edge));
            let entry=counts.entry(pair).or_insert((0,on_boundary));
            entry.0+=1;
        }
    }
    assert!(boundary_hits>0);
    assert!((area-expected).abs()<1e-6,"3D area {area} vs {expected}");
    for (e,(n,on_boundary)) in counts {
        assert!(n==2 || (n==1 && on_boundary),"unmatched non-boundary or non-manifold edge {e:?}: {n}");
    }
}

#[test]
fn contour_loops_preserve_hole_winding_and_edge_ids() {
    let tris=window(DVec2::new(-500.0,499.0));
    let em=edges(&tris);
    let regions=merge_coplanar_regions(&tris,&em);
    assert_eq!(regions.len(),1);
    let c=build_contours(&regions[0],&tris).unwrap();
    assert_eq!(c.rings.len(),2);
    assert!(!c.rings[0].is_hole && c.rings[1].is_hole);
    assert_eq!(c.rings[0].sides.len(),12);
    assert_eq!(c.rings[1].sides.len(),4);
    assert!(c.rings[0].signed_area>0.0 && c.rings[1].signed_area<0.0);
    assert!((c.area-3.64).abs()<1e-9);
    for r in &c.rings {
        for i in 0..r.sides.len() {
            let s=r.sides[i];
            assert_eq!(s.b,r.sides[(i+1)%r.sides.len()].a);
            assert_eq!(em.edges[s.source.edge].count,1);
        }
    }
    assert!(!c.contains(DVec2::new(-501.4,498.4)));
    assert!(c.contains(DVec2::new(-502.0,498.4)));
}

#[test]
fn qem_clip_window_negative_tiles_is_conforming_and_deterministic() {
    let tris=window(DVec2::ZERO);
    let em=edges(&tris);
    let r=merge_coplanar_regions(&tris,&em);
    let c=build_contours(&r[0],&tris).unwrap();
    let tile=qem_tile();
    let out=clip_tile(&tile,&c,ClipLimits::default()).unwrap();
    assert!(out.stats.boundary_triangles>0 && out.stats.whole_triangles>0);
    assert!(out.stats.tiles_used>1);
    assert!(out.triangles.iter().any(|t|t.stamp[0]<0 && t.stamp[1]<0));
    for t in &out.triangles {
        assert_eq!(t.mat,7);
        let [a,b,c]=t.vertices.each_ref().map(|v|v.uv);
        // Sample an interior barycentric grid, not merely the centroid.
        for i in 1..10 { for j in 1..10-i {
            let p=a*(i as f64/10.0)+b*(j as f64/10.0)+c*((10-i-j) as f64/10.0);
            assert!(!(p.x > -1.7+1e-9 && p.x < -1.1-1e-9 && p.y > -0.9+1e-9 && p.y < -0.3-1e-9),
                "triangle enters the hole at {p:?}");
        }}
    }
    assert_conforming(&out,&em,3.64);
    assert_eq!(out,clip_tile(&tile,&c,ClipLimits::default()).unwrap());
}

#[test]
fn far_offset_mirrored_uv_reprojects_outward() {
    let mut tris=window(DVec2::new(-500.0,499.0));
    for t in &mut tris { for uv in &mut t.uv { uv.x = -uv.x; } }
    let em=edges(&tris);
    let r=merge_coplanar_regions(&tris,&em);
    let c=build_contours(&r[0],&tris).unwrap();
    assert!(c.rings[0].signed_area<0.0 && c.rings[1].signed_area>0.0);
    let tile=Tile { uv:vec![DVec2::ZERO,DVec2::X,DVec2::ONE,DVec2::Y],triangles:vec![[0,1,2],[0,2,3]] };
    let out=clip_tile(&tile,&c,ClipLimits::default()).unwrap();
    assert_conforming(&out,&em,3.64);
    assert!(out.triangles.iter().all(|t|t.stamp[0]>=500 && t.stamp[1]>=497));
}

#[test]
fn separate_regions_keep_canonical_seam_parameters() {
    let mut tris=quad(-1.0,0.0,0.0,1.0,DVec2::new(0.23,0.11),3).to_vec();
    tris.extend(quad(0.0,1.0,0.0,1.0,DVec2::new(0.61,0.42),4));
    let em=edges(&tris);
    let seam=em.edges.iter().position(|e|e.count==2 && e.a.x==0.0 && e.b.x==0.0).unwrap();
    let r=merge_coplanar_regions(&tris,&em);
    assert_eq!(r.len(),2);
    let tile=qem_tile();
    for region in r {
        let c=build_contours(&region,&tris).unwrap();
        let out=clip_tile(&tile,&c,ClipLimits::default()).unwrap();
        assert_conforming(&out,&em,1.0);
        let mut hits:Vec<_>=out.triangles.iter().flat_map(|t|t.vertices.iter())
            .flat_map(|v|v.boundary.iter()).filter(|h|h.edge==seam).map(|h|h.t).collect();
        hits.sort_by(f64::total_cmp);
        assert!(hits.len()>2);
        assert!(hits[0]<1e-8 && *hits.last().unwrap()>1.0-1e-8);
    }
}

#[test]
fn invalid_contour_and_budget_are_errors_not_fallbacks() {
    let tris=window(DVec2::ZERO);
    let em=edges(&tris);
    let mut r=merge_coplanar_regions(&tris,&em).remove(0);
    let c=build_contours(&r,&tris).unwrap();
    let tile=Tile { uv:vec![DVec2::ZERO,DVec2::X,DVec2::ONE,DVec2::Y],triangles:vec![[0,1,2],[0,2,3]] };
    let err=clip_tile(&tile,&c,ClipLimits { max_tiles:1,..ClipLimits::default() }).unwrap_err();
    assert!(err.contains("budget"));
    let err=clip_tile(&tile,&c,ClipLimits { max_output_tris:1,..ClipLimits::default() }).unwrap_err();
    assert!(err.contains("budget"));
    r.boundary.pop();
    assert!(build_contours(&r,&tris).is_err());
}


#[test]
fn collinear_source_corners_on_clipped_edges_are_not_lost() {
    // An off-grid chart boundary crosses non-dyadic tile diagonals, with
    // collinear original corners on its top and bottom contour.
    let mut tris=quad(0.08,0.37,0.11,0.67,DVec2::ZERO,3).to_vec();
    tris.extend(quad(0.37,0.88,0.11,0.67,DVec2::ZERO,3));
    let em=edges(&tris);
    let r=merge_coplanar_regions(&tris,&em);
    assert_eq!(r.len(),1);
    let c=build_contours(&r[0],&tris).unwrap();
    let tile=Tile {
        uv:vec![DVec2::ZERO,DVec2::X,DVec2::ONE,DVec2::Y,DVec2::new(7.0/24.0,3.0/24.0)],
        triangles:vec![[0,1,4],[1,2,4],[2,3,4],[3,0,4]],
    };
    let out=clip_tile(&tile,&c,ClipLimits::default()).unwrap();
    assert_conforming(&out,&em,0.8*0.56);
    for y in [0.11,0.67] {
        assert!(out.triangles.iter().flat_map(|t|t.vertices.iter())
            .any(|v|(v.uv-DVec2::new(0.37,y)).length()<1e-10 && v.boundary.len()>=2));
    }
}

#[test]
fn hole_inside_one_tile_triangle_and_coincident_outer_edges() {
    // The complete hole is contained in the lower triangle of a two-face
    // tile, while the exterior coincides with all four tile borders.
    let xs=[0.0,0.65,0.8,1.0];
    let ys=[0.0,0.1,0.2,1.0];
    let mut tris=Vec::new();
    for y in 0..3 { for x in 0..3 {
        if x==1 && y==1 { continue; }
        tris.extend(quad(xs[x],xs[x+1],ys[y],ys[y+1],DVec2::ZERO,7));
    }}
    let em=edges(&tris);
    let r=merge_coplanar_regions(&tris,&em);
    assert_eq!(r.len(),1);
    let c=build_contours(&r[0],&tris).unwrap();
    let tile=Tile { uv:vec![DVec2::ZERO,DVec2::X,DVec2::ONE,DVec2::Y],triangles:vec![[0,1,2],[0,2,3]] };
    let out=clip_tile(&tile,&c,ClipLimits::default()).unwrap();
    assert_conforming(&out,&em,0.985);
    for t in &out.triangles {
        let [a,b,c]=t.vertices.each_ref().map(|v|v.uv);
        for i in 1..10 { for j in 1..10-i {
            let p=a*(i as f64/10.0)+b*(j as f64/10.0)+c*((10-i-j) as f64/10.0);
            assert!(!(p.x>0.65+1e-9 && p.x<0.8-1e-9 && p.y>0.1+1e-9 && p.y<0.2-1e-9));
        }}
    }
}
