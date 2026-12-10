//! Heterogeneous material maps with one shared geometry/seam assembly.
use adaptcdt_core::params::Params;
use adaptcdt_core::qem_pipeline::{process_qem_materials,MaterialHeight};
use adaptcdt_core::topology::MeshInput;
use std::collections::{BTreeMap,BTreeSet};

struct Fixture {
    p:Vec<f32>, n:Vec<f32>, loops:Vec<u32>, selected:Vec<f32>,
    a:Vec<f32>, b:Vec<f32>, extra:Vec<f32>, eps:Vec<f32>,
    h0:Vec<f32>, h1:Vec<f32>,
}
impl Fixture {
    fn new()->Self {
        let mut f=Self {p:vec![],n:vec![],loops:(0..8).collect(),
            selected:vec![],a:vec![],b:vec![],extra:vec![],eps:vec![0.002;8],
            h0:(0..24*24).map(|i|if (7..9).contains(&(i%24)){0.0}else{1.0}).collect(),
            h1:(0..16*16).map(|i|if (9..11).contains(&(i/16)){0.0}else{0.5}).collect()};
        for (mat,x0) in [(0,-1.0f32),(1,0.0)] {
            for (x,y) in [(x0,0.),(x0+1.,0.),(x0+1.,1.),(x0,1.)] {
                f.p.extend_from_slice(&[x,y,0.]);
                f.n.extend_from_slice(&[0.,0.,1.]);
                let a=[x+0.234375,y+0.109375];
                let b=[x+0.609375,y+0.421875];
                let extra=[x*0.5+mat as f32,y*2.0];
                f.a.extend_from_slice(&a);
                f.b.extend_from_slice(&b);
                f.extra.extend_from_slice(&extra);
                f.selected.extend_from_slice(if mat==0 {&a} else {&b});
            }
        }
        f
    }
    fn input(&self)->MeshInput<'_> {
        MeshInput {positions:&self.p,normals:&self.n,loop_verts:&self.loops,loop_uvs:&self.selected,
            poly_starts:&[0,4],poly_totals:&[4,4],poly_mat_ids:&[3,7],vert_epsilon:&self.eps,
            disp_map:&[],disp_w:0,disp_h:0,disp_height_m:0.,midlevel:0.5}
    }
    fn maps(&self)->BTreeMap<u16,MaterialHeight<'_>> {
        BTreeMap::from([
            (3,MaterialHeight {pixels:&self.h0,width:24,height:24,height_m:0.12}),
            (7,MaterialHeight {pixels:&self.h1,width:16,height:16,height_m:0.4}),
        ])
    }
}
fn params()->Params {
    Params {use_qem:true,qem_grid:0,blur_sigma_px:0.,min_edge_len_m:0.005,
        mask_falloff_m:0.02,compute_residual_normal:true,..Params::default()}
}

#[test]
fn material_tiles_and_named_uvs_share_one_welded_seam() {
    let f=Fixture::new();
    let out=process_qem_materials(&f.input(),&params(),&f.maps(),&[&f.a,&f.b,&f.extra]).unwrap();
    let o=&out.mesh;
    assert_eq!(o.stats.engine,"qem");
    assert!(!o.stats.fallback_unrefined);
    assert_eq!(o.stats.qem_tiles_built,2);
    assert_eq!(o.stats.qem_regions,2);
    assert_eq!(o.stats.qem_shared_edges,1);
    assert_eq!(out.material_stats[&3].grid,24);
    assert_eq!(out.material_stats[&7].grid,16);
    assert_eq!(out.material_stats[&3].height_m,0.12);
    assert_eq!(out.material_stats[&7].height_m,0.4);
    for m in out.material_stats.values() {assert!(m.tile_triangles>2);}
    assert_eq!(out.residual_maps[&3].len(),24*24*3);
    assert_eq!(out.residual_maps[&7].len(),16*16*3);
    assert!(o.residual_normal_map.is_none());
    assert_eq!(out.uv_layers.len(),3);
    assert!(out.uv_layers.iter().all(|l|l.len()==o.loop_uvs.len()));
    let mut inc=BTreeMap::<(u32,u32),(usize,i32)>::new();
    let mut seam=BTreeMap::<u32,BTreeSet<u16>>::new();
    let mut areas=BTreeMap::<u16,f64>::new();
    let pos=|v:u32| {let p=&o.positions[v as usize*3..v as usize*3+3]; [p[0] as f64,p[1] as f64,p[2] as f64]};
    for (ti,t) in o.loop_verts.chunks_exact(3).enumerate() {
        let mat=o.poly_mat_ids[ti];
        let (a,b,c)=(pos(t[0]),pos(t[1]),pos(t[2]));
        let area=((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))*0.5;
        assert!(area>0.);
        *areas.entry(mat).or_default()+=area;
        for k in 0..3 {
            let v=t[k];
            let p=pos(v);
            assert_eq!(p[2],0.);
            let i=(ti*3+k)*2;
            let expected=[[p[0]+0.234375,p[1]+0.109375],[p[0]+0.609375,p[1]+0.421875],
                [p[0]*0.5+if mat==3 {0.0}else{1.0},p[1]*2.0]];
            for (li,layer) in out.uv_layers.iter().enumerate() {
                for j in 0..2 {assert!((layer[i+j] as f64-expected[li][j]).abs()<2e-6);}
            }
            let chosen=if mat==3 {0}else{1};
            assert_eq!(&o.loop_uvs[i..i+2],&out.uv_layers[chosen][i..i+2]);
            if p[0]==0. {
                assert_eq!(o.disp_mask[v as usize],0.);
                seam.entry(v).or_default().insert(mat);
            }
            let w=t[(k+1)%3];
            let e=inc.entry((v.min(w),v.max(w))).or_insert((0,0));
            e.0+=1;
            e.1+=if v<w {1}else{-1};
        }
    }
    assert!(seam.len()>2);
    assert!(seam.values().all(|s|*s==BTreeSet::from([3,7])));
    assert!((areas[&3]-1.).abs()<1e-5 && (areas[&7]-1.).abs()<1e-5);
    for ((a,b),(n,dir)) in inc {
        let (p,q)=(pos(a),pos(b));
        let outside=[(0,-1.),(0,1.),(1,0.),(1,1.)].iter()
            .any(|&(k,v)|(p[k]-v).abs()<1e-6 && (q[k]-v).abs()<1e-6);
        assert!((n==2 && dir==0)||(n==1 && outside),"unmatched edge {a}-{b}");
    }
}

#[test]
fn missing_material_and_non_affine_auxiliary_uv_fail_explicitly() {
    let mut f=Fixture::new();
    {
        let mut maps=f.maps();
        maps.remove(&7);
        let err=process_qem_materials(&f.input(),&params(),&maps,&[&f.a,&f.b]).err().unwrap();
        assert!(err.contains("missing displacement map for material 7"),"{err}");
    }
    f.extra[4]+=0.25; // one corner cannot be reconstructed by one affine chart
    let err=process_qem_materials(&f.input(),&params(),&f.maps(),&[&f.extra]).err().unwrap();
    assert!(err.contains("unsupported auxiliary UV layer"),"{err}");
    let mut legacy=params();
    legacy.use_qem=false;
    assert!(process_qem_materials(&f.input(),&legacy,&f.maps(),&[]).is_err());
}
