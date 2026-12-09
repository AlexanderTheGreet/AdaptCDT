//! Public process_mesh integration tests. These must fail if the requested
//! QEM path is replaced by the legacy CDT or the unrefined fallback.
use adaptcdt_core::image_analysis::Gray;
use adaptcdt_core::params::Params;
use adaptcdt_core::pipeline::{process_mesh,MeshOutput};
use adaptcdt_core::topology::MeshInput;
use glam::{DVec2,DVec3};
use std::collections::{BTreeMap,BTreeSet};

#[derive(Default,Clone)]
struct Mesh {
    p:Vec<f32>, n:Vec<f32>, lv:Vec<u32>, uv:Vec<f32>,
    ps:Vec<u32>, pt:Vec<u32>, mat:Vec<u16>, eps:Vec<f32>,
}

impl Mesh {
    fn quad(&mut self,x0:f32,x1:f32,y0:f32,y1:f32,offset:[f32;2],mat:u16) {
        self.ps.push(self.lv.len() as u32);
        self.pt.push(4);
        self.mat.push(mat);
        for (x,y) in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)] {
            self.lv.push((self.p.len()/3) as u32);
            self.p.extend_from_slice(&[x,y,0.0]);
            self.n.extend_from_slice(&[0.0,0.0,1.0]);
            self.uv.extend_from_slice(&[x+offset[0],y+offset[1]]);
            self.eps.push(0.002);
        }
    }
    fn input<'a>(&'a self,img:&'a Gray)->MeshInput<'a> {
        MeshInput {positions:&self.p,normals:&self.n,loop_verts:&self.lv,
            loop_uvs:&self.uv,poly_starts:&self.ps,poly_totals:&self.pt,
            poly_mat_ids:&self.mat,vert_epsilon:&self.eps,disp_map:&img.data,
            disp_w:img.w,disp_h:img.h,disp_height_m:0.1,midlevel:0.5}
    }
}
fn groove()->Gray {
    let n=24;
    Gray::new(n,n,(0..n*n).map(|i|if i%n==7 || i%n==8 {0.0} else {1.0}).collect())
}
fn options()->Params {
    Params {use_qem:true,qem_grid:24,min_edge_len_m:0.005,blur_sigma_px:0.0,
        mask_falloff_m:0.02,compute_residual_normal:true,..Params::default()}
}
fn p(o:&MeshOutput,id:u32)->DVec3 {
    let i=id as usize*3;
    DVec3::new(o.positions[i] as f64,o.positions[i+1] as f64,o.positions[i+2] as f64)
}
fn uv(o:&MeshOutput,k:usize)->DVec2 {
    DVec2::new(o.loop_uvs[k*2] as f64,o.loop_uvs[k*2+1] as f64)
}
fn diagnostics(o:&MeshOutput,regions:usize) {
    assert_eq!(o.stats.engine,"qem");
    assert!(!o.stats.fallback_unrefined);
    assert_eq!(o.stats.qem_regions,regions);
    assert_eq!(o.stats.qem_tiles_built,1);
    assert_eq!(o.stats.qem_grid,24);
    assert!(o.stats.qem_tile_triangles>2 && o.stats.qem_tile_triangles<2*24*24);
    assert!(o.stats.qem_stamps>=regions);
    assert!(o.stats.qem_boundary_triangles>0);
    assert!((o.stats.qem_epsilon_m-0.002).abs()<1e-8);
    assert_eq!(o.stats.tris_out,o.poly_mat_ids.len());
    assert_eq!(o.stats.verts_out,o.positions.len()/3);
    assert_eq!(o.loop_verts.len(),o.poly_mat_ids.len()*3);
    assert_eq!(o.loop_uvs.len(),o.loop_verts.len()*2);
    assert_eq!(o.disp_mask.len(),o.positions.len()/3);
    assert!(o.disp_mask.iter().all(|v|(0.0..=1.0).contains(v)));
    assert_eq!(o.residual_normal_map.as_ref().unwrap().len(),24*24*3);
    assert!(o.positions.chunks_exact(3).all(|p|p[2]==0.0));
}

fn check_mesh(o:&MeshOutput,area:f64,external:impl Fn(DVec3,DVec3)->bool) {
    let mut edges=BTreeMap::<(u32,u32),(usize,i32)>::new();
    let mut sum=0.0;
    for t in o.loop_verts.chunks_exact(3) {
        let (a,b,c)=(p(o,t[0]),p(o,t[1]),p(o,t[2]));
        let cross=(b-a).cross(c-a);
        assert!(cross.z>0.0,"nonpositive output triangle");
        sum+=cross.z*0.5;
        for k in 0..3 {
            let (a,b)=(t[k],t[(k+1)%3]);
            assert_ne!(a,b);
            let e=edges.entry((a.min(b),a.max(b))).or_insert((0,0));
            e.0+=1;
            e.1+=if a<b {1} else {-1};
        }
    }
    assert!((sum-area).abs()<1e-5,"area {sum} vs {area}");
    for ((a,b),(n,dir)) in edges {
        assert!((n==2 && dir==0) || (n==1 && external(p(o,a),p(o,b))),
            "T-junction, crack or non-manifold edge {a}-{b}, count {n}");
        if n==1 {
            assert_eq!(o.disp_mask[a as usize],0.0);
            assert_eq!(o.disp_mask[b as usize],0.0);
        }
    }
}
fn rectangle_edge(a:DVec3,b:DVec3,x0:f64,x1:f64,y0:f64,y1:f64)->bool {
    let eq=|x:f64,y:f64|(x-y).abs()<1e-6;
    (eq(a.x,x0)&&eq(b.x,x0)) || (eq(a.x,x1)&&eq(b.x,x1))
        || (eq(a.y,y0)&&eq(b.y,y0)) || (eq(a.y,y1)&&eq(b.y,y1))
}

#[test]
fn explicit_qem_preserves_narrow_groove_and_planar_storage() {
    let mut m=Mesh::default();
    m.quad(0.0,1.0,0.0,1.0,[0.0,0.0],5);
    let img=groove();
    let o=process_mesh(&m.input(&img),&options()).unwrap();
    diagnostics(&o,1);
    check_mesh(&o,1.0,|a,b|rectangle_edge(a,b,0.0,1.0,0.0,1.0));
    assert!(o.disp_mask.contains(&1.0));
    // Independently compare reconstructed height (using the output UVs and
    // the original map) at the dense sample lattice; QEM error is not merely
    // inferred from a nonzero triangle count.
    for y in 0..=24 { for x in 0..=24 {
        let q=DVec2::new(x as f64/24.0,y as f64/24.0);
        let mut found=false;
        for k in (0..o.loop_verts.len()).step_by(3) {
            let (a,b,c)=(uv(&o,k),uv(&o,k+1),uv(&o,k+2));
            let den=(b-a).perp_dot(c-a);
            let wb=(q-a).perp_dot(c-a)/den;
            let wc=(b-a).perp_dot(q-a)/den;
            let wa=1.0-wb-wc;
            if wa.min(wb).min(wc)< -1e-6 {continue;}
            let h=wa*img.sample(a.x,a.y) as f64+wb*img.sample(b.x,b.y) as f64
                +wc*img.sample(c.x,c.y) as f64;
            assert!((h-img.sample(q.x,q.y) as f64).abs()*0.1<=0.00202,
                "height error at {q:?}");
            found=true;
            break;
        }
        assert!(found,"uncovered UV sample {q:?}");
    }}
    let repeat=process_mesh(&m.input(&img),&options()).unwrap();
    assert_eq!(o.positions,repeat.positions);
    assert_eq!(o.loop_verts,repeat.loop_verts);
    assert_eq!(o.loop_uvs,repeat.loop_uvs);
    assert_eq!(o.disp_mask,repeat.disp_mask);
}

#[test]
fn public_qem_welds_material_seams_but_keeps_loop_uvs() {
    let mut m=Mesh::default();
    // Binary-exact chart offsets, intentionally different phases.
    m.quad(-1.0,0.0,0.0,1.0,[0.234375,0.109375],3);
    m.quad(0.0,1.0,0.0,1.0,[0.609375,0.421875],4);
    let img=groove();
    let o=process_mesh(&m.input(&img),&options()).unwrap();
    diagnostics(&o,2);
    assert_eq!(o.stats.qem_shared_edges,1);
    assert!(o.stats.qem_inserted_boundary_samples>0);
    check_mesh(&o,2.0,|a,b|rectangle_edge(a,b,-1.0,1.0,0.0,1.0));
    let mut seam=BTreeMap::<u32,BTreeMap<u16,DVec2>>::new();
    for (i,&id) in o.loop_verts.iter().enumerate() {
        let pp=p(&o,id);
        let mat=o.poly_mat_ids[i/3];
        let off=if mat==3 {DVec2::new(0.234375,0.109375)} else {DVec2::new(0.609375,0.421875)};
        assert!((uv(&o,i)-DVec2::new(pp.x,pp.y)-off).length()<2e-6);
        if pp.x==0.0 {
            assert_eq!(o.disp_mask[id as usize],0.0);
            seam.entry(id).or_default().insert(mat,uv(&o,i));
        }
    }
    assert!(seam.len()>2);
    for (_,charts) in seam {
        assert_eq!(charts.keys().copied().collect::<BTreeSet<_>>(),BTreeSet::from([3,4]));
        assert!((charts[&3]-charts[&4]).length()>0.1);
    }
}

#[test]
fn public_qem_keeps_window_hole_and_negative_uv_tiles() {
    let mut m=Mesh::default();
    let xs=[-2.40625,-1.703125,-1.109375,-0.40625];
    let ys=[-1.59375,-0.90625,-0.296875,0.40625];
    for y in 0..3 { for x in 0..3 {
        if x==1 && y==1 {continue;}
        m.quad(xs[x],xs[x+1],ys[y],ys[y+1],[0.0,0.0],7);
    }}
    let img=groove();
    let o=process_mesh(&m.input(&img),&options()).unwrap();
    diagnostics(&o,1);
    assert_eq!(o.stats.tris_in,16);
    assert!(o.stats.qem_stamps>1);
    let hole=(xs[2]-xs[1]) as f64*(ys[2]-ys[1]) as f64;
    let on_hole=|a:DVec3,b:DVec3| {
        let within=|p:DVec3|p.x>=xs[1] as f64-1e-6 && p.x<=xs[2] as f64+1e-6
            && p.y>=ys[1] as f64-1e-6 && p.y<=ys[2] as f64+1e-6;
        within(a)&&within(b)&&rectangle_edge(a,b,xs[1] as f64,xs[2] as f64,ys[1] as f64,ys[2] as f64)
    };
    check_mesh(&o,4.0-hole,|a,b|rectangle_edge(a,b,xs[0] as f64,xs[3] as f64,
        ys[0] as f64,ys[3] as f64)||on_hole(a,b));
    for f in o.loop_verts.chunks_exact(3) {
        let (a,b,c)=(p(&o,f[0]),p(&o,f[1]),p(&o,f[2]));
        for i in 1..10 { for j in 1..10-i {
            let q=(a*i as f64+b*j as f64+c*(10-i-j) as f64)/10.0;
            assert!(!(q.x>xs[1] as f64+1e-7 && q.x<xs[2] as f64-1e-7
                && q.y>ys[1] as f64+1e-7 && q.y<ys[2] as f64-1e-7));
        }}
    }
}

#[test]
fn qem_budget_and_degenerate_uv_are_explicit_errors_legacy_remains_available() {
    let mut m=Mesh::default();
    m.quad(0.0,1.0,0.0,1.0,[0.0,0.0],5);
    let img=groove();
    let mut params=options();
    params.max_total_verts=3;
    let err=process_mesh(&m.input(&img),&params).err().unwrap();
    assert!(err.starts_with("QEM:") && err.contains("budget"),"{err}");
    m.uv.fill(0.0);
    let err=process_mesh(&m.input(&img),&options()).err().unwrap();
    assert!(err.starts_with("QEM:") && err.contains("nondegenerate"),"{err}");
    let legacy=process_mesh(&m.input(&img),&Params::default()).unwrap();
    assert_eq!(legacy.stats.engine,"greedy_cdt");
    assert_eq!(legacy.stats.qem_tiles_built,0);
}
