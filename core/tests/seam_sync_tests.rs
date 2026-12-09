//! Seam synchronization tests: actual QEM clipping, different UV charts and
//! materials, exact shared 3D coordinates, incidence and explicit errors.
use adaptcdt_core::contours::{build_contours,RegionContours};
use adaptcdt_core::image_analysis::Gray;
use adaptcdt_core::qem_tile::{build_tile,TileOptions};
use adaptcdt_core::seam_sync::{synchronize_regions,SyncOutput};
use adaptcdt_core::tile_clip::{clip_tile,ClipLimits,ClipOutput};
use adaptcdt_core::topology::{build_edge_map,classify_edges,merge_coplanar_regions,EdgeMap,Tri};
use glam::{DVec2,DVec3};
use std::collections::{BTreeMap,BTreeSet};

fn quad(x0:f64,x1:f64,offset:DVec2,mat:u16) -> [Tri;2] {
    let p=[DVec3::new(x0,0.0,2.0),DVec3::new(x1,0.0,2.0),
        DVec3::new(x1,1.0,2.0),DVec3::new(x0,1.0,2.0)];
    let uv=p.map(|p|DVec2::new(p.x,p.y)+offset);
    let make=|i:[usize;3]|Tri { p:i.map(|j|p[j]),uv:i.map(|j|uv[j]),n:[DVec3::Z;3],
        eps:[0.002;3],mat,face_n:DVec3::Z,degenerate:false };
    [make([0,1,2]),make([0,2,3])]
}

fn fixture(sharp:bool) -> (EdgeMap,usize,Vec<RegionContours>,Vec<ClipOutput>) {
    let mut tris=quad(-1.0,0.0,DVec2::new(0.23,0.11),3).to_vec();
    let mut right=quad(0.0,1.0,DVec2::new(0.61,0.42),4);
    if sharp {
        for t in &mut right {
            for p in &mut t.p { *p=DVec3::new(0.0,p.y,2.0+p.x); }
            t.face_n=(t.p[1]-t.p[0]).cross(t.p[2]-t.p[0]).normalize();
            t.n=[t.face_n;3];
        }
    }
    tris.extend(right);
    let mut em=build_edge_map(&tris);
    classify_edges(&mut em,45.0);
    let seam=em.edges.iter().position(|e|e.count==2 && e.a.x==0.0 && e.b.x==0.0
        && e.a.z==2.0 && e.b.z==2.0).unwrap();
    assert_eq!(em.edges[seam].lock,sharp);
    let r=merge_coplanar_regions(&tris,&em);
    assert_eq!(r.len(),2);
    let contours:Vec<_>=r.iter().map(|r|build_contours(r,&tris).unwrap()).collect();
    let n=24;
    let img=Gray::new(n,n,(0..n*n).map(|i|if i%n==7 || i%n==8 {0.0} else {1.0}).collect());
    let tile=build_tile(&img,TileOptions { grid:24,uv_scale_m:1.0,height_m:0.1,
        epsilon_m:0.002,target_detail_m:0.005,triangle_budget:None }).unwrap();
    assert!(tile.triangles.len()>2 && tile.triangles.len()<2*24*24);
    let clips:Vec<_>=contours.iter().map(|c|clip_tile(&tile,c,ClipLimits::default()).unwrap()).collect();
    (em,seam,contours,clips)
}

fn old_params(c:&ClipOutput,id:usize)->BTreeSet<i64> {
    c.triangles.iter().flat_map(|t|t.vertices.iter())
        .flat_map(|v|v.boundary.iter()).filter(|h|h.edge==id)
        .map(|h|(h.t*1e8).round() as i64).collect()
}

fn exact_samples(c:&ClipOutput,id:usize)->Vec<(f64,DVec3,DVec2)> {
    let mut out:Vec<_>=c.triangles.iter().flat_map(|t|t.vertices.iter()).flat_map(|v|
        v.boundary.iter().filter(move |h|h.edge==id).map(move |h|(h.t,v.pos,v.uv))).collect();
    out.sort_by(|a,b|a.0.total_cmp(&b.0));
    for w in out.windows(2) {
        if w[0].0==w[1].0 { assert_eq!(w[0],w[1]); }
    }
    out.dedup_by(|a,b|a.0==b.0);
    out
}

fn assert_joined(em:&EdgeMap,seam:usize,contours:&[RegionContours],before:&[ClipOutput],s:&SyncOutput) {
    assert_ne!(old_params(&before[0],seam),old_params(&before[1],seam),
        "test must start from different subdivisions");
    assert_eq!(s.stats.shared_edges,1);
    assert!(s.stats.inserted_boundary_samples>0 && s.stats.added_triangles>0);
    let a=exact_samples(&s.outputs[0],seam);
    let b=exact_samples(&s.outputs[1],seam);
    assert_eq!(a.len(),b.len());
    assert_eq!(a.len(),s.samples[&seam].len());
    assert!(a.len()>2);
    for ((x,y),sample) in a.iter().zip(&b).zip(&s.samples[&seam]) {
        assert_eq!(x.0,y.0);
        assert_eq!(x.0,sample.t);
        // No tolerance: geometric endpoints are exactly shared.
        assert_eq!(x.1.to_array().map(f64::to_bits),y.1.to_array().map(f64::to_bits));
        assert_eq!(x.1,sample.pos);
        assert!((x.1-em.edges[seam].a.lerp(em.edges[seam].b,x.0)).length()<1e-10);
        assert!((x.2-y.2).length()>0.1,"chart loop UVs were collapsed");
        assert!((contours[0].projection.map(x.2)-x.1).length()<1e-10);
        assert!((contours[1].projection.map(y.2)-y.1).length()<1e-10);
    }
    for c in before {
        for t in c.triangles.iter().flat_map(|t|t.vertices.iter())
            .flat_map(|v|v.boundary.iter()).filter(|h|h.edge==seam).map(|h|h.t) {
            assert!(a.iter().any(|s|(s.0-t).abs()<1e-9),"original seam sample was lost");
        }
    }

    // Count actual output geometric subedges, not just sample metadata.
    // Every seam interval has one incident triangle on each chart.
    type Key=[i64;3];
    let key=|v:DVec3|v.to_array().map(|x|(x*1e8).round() as i64);
    let mut all=BTreeMap::<(Key,Key),(usize,i32,bool)>::new();
    let mut seam_edges=BTreeMap::<(Key,Key),[usize;2]>::new();
    for (i,c) in s.outputs.iter().enumerate() {
        let mut area=0.0;
        for t in &c.triangles {
            assert_eq!(t.mat,contours[i].mat);
            let v=&t.vertices;
            let cross=(v[1].pos-v[0].pos).cross(v[2].pos-v[0].pos);
            assert!(cross.dot(contours[i].normal)>0.0);
            area+=cross.length()*0.5;
            for k in 0..3 {
                let (p,q)=(&v[k],&v[(k+1)%3]);
                let (a,b)=(key(p.pos),key(q.pos));
                assert_ne!(a,b);
                let e=(a.min(b),a.max(b));
                let common=p.boundary.iter().find(|h|q.boundary.iter().any(|j|h.edge==j.edge));
                let external=common.is_some_and(|h|em.edges[h.edge].count==1);
                let val=all.entry(e).or_insert((0,0,external));
                val.0+=1;
                val.1+=if a<b {1} else {-1};
                if common.is_some_and(|h|h.edge==seam) {
                    seam_edges.entry(e).or_insert([0;2])[i]+=1;
                }
            }
        }
        assert!((area-1.0).abs()<1e-6,"chart area changed: {area}");
    }
    for (e,(n,dir,external)) in all {
        assert!((n==2 && dir==0) || (n==1 && external),
            "crack, T-junction or non-manifold subedge {e:?}: {n}");
    }
    assert_eq!(seam_edges.len(),a.len()-1);
    for w in a.windows(2) {
        let (p,q)=(key(w[0].1),key(w[1].1));
        assert_eq!(seam_edges.get(&(p.min(q),p.max(q))),Some(&[1,1]));
    }
}

#[test]
fn different_material_uv_regions_share_every_geometric_interval() {
    let (em,seam,c,clips)=fixture(false);
    let saved=clips.clone();
    let s=synchronize_regions(&c,&clips,&em,1_000_000).unwrap();
    assert_joined(&em,seam,&c,&clips,&s);
    assert_eq!(clips,saved);
    assert_eq!(s,synchronize_regions(&c,&clips,&em,1_000_000).unwrap());
}

#[test]
fn locked_sharp_corner_has_identical_samples_on_both_planes() {
    let (em,seam,c,clips)=fixture(true);
    let s=synchronize_regions(&c,&clips,&em,1_000_000).unwrap();
    assert_joined(&em,seam,&c,&clips,&s);
    assert!(s.samples[&seam].iter().all(|p|p.pos.x==0.0 && p.pos.z==2.0));
}

#[test]
fn incomplete_incidence_and_split_budget_return_errors() {
    let (em,_,c,clips)=fixture(false);
    let err=synchronize_regions(&c[..1],&clips[..1],&em,1_000_000).unwrap_err();
    assert!(err.contains("incidence"),"{err}");
    let before=clips.iter().map(|c|c.triangles.len()).sum();
    let err=synchronize_regions(&c,&clips,&em,before).unwrap_err();
    assert!(err.contains("budget"),"{err}");
}

#[test]
fn missing_boundary_interval_is_not_silently_accepted() {
    let (em,seam,c,mut clips)=fixture(false);
    let i=clips[0].triangles.iter().position(|t| {
        (0..3).any(|k| {
            let a=&t.vertices[k];
            let b=&t.vertices[(k+1)%3];
            a.boundary.iter().any(|h|h.edge==seam)
                && b.boundary.iter().any(|h|h.edge==seam)
        })
    }).unwrap();
    clips[0].triangles.remove(i);
    assert!(synchronize_regions(&c,&clips,&em,1_000_000).is_err());
}
