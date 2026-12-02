use ndarray::{Array2, array};
use proptest::prelude::*;
use raso_manifold::{Isomap, KnnGraph, ManifoldError, SpectralEmbedding};

fn distances(x: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((x.nrows(), x.nrows()), |(i,j)| {
        (0..x.ncols()).fold(0.0_f64, |a,k| a.hypot(x[[i,k]]-x[[j,k]]))
    })
}
fn close(a: &Array2<f64>, b: &Array2<f64>, tol: f64) {
    assert_eq!(a.dim(), b.dim());
    for (x,y) in a.iter().zip(b) { assert!((x-y).abs() < tol, "{x} != {y}"); }
}

#[test]
fn knn_graph_excludes_self_symmetrizes_and_preserves_zero_distance_edges() {
    let x = array![[0.], [0.], [2.]];
    let graph = KnnGraph::from_data(x.view(), 1).unwrap();
    let a = graph.affinity();
    close(a, &array![[0.,1.,0.5],[1.,0.,0.],[0.5,0.,0.]], 1e-14);
    let d = graph.shortest_paths().unwrap();
    close(&d, &array![[0.,0.,2.],[0.,0.,2.],[2.,2.,0.]], 1e-14);
}

#[test]
fn path_laplacian_has_known_spectrum_and_weighted_orthonormal_embedding() {
    // Analytic normalized path graph: eigenvalues 0, 1, 2.
    let a = array![[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]];
    let mut model = SpectralEmbedding::new().n_components(2);
    let y = model.fit_transform_affinity(a.view()).unwrap();
    let evals = model.eigenvalues().unwrap();
    assert!((evals[0]-1.).abs() < 1e-12);
    assert!((evals[1]-2.).abs() < 1e-12);
    let deg = [1.,2.,1.];
    for col in 0..2 {
        assert!((0..3).map(|i|deg[i]*y[[i,col]]).sum::<f64>().abs()<1e-12);
        for other in 0..2 {
            let gram=(0..3).map(|i|deg[i]*y[[i,col]]*y[[i,other]]).sum::<f64>();
            assert!((gram-if col==other {1.}else{0.}).abs()<1e-12);
        }
        for i in 0..3 {
            let ly=(0..3).map(|j| if i==j {deg[i]*y[[i,col]]}else{-a[[i,j]]*y[[j,col]]}).sum::<f64>();
            assert!((ly-evals[col]*deg[i]*y[[i,col]]).abs()<1e-12);
        }
    }
    let s=1.0/2.0_f64.sqrt();
    close(model.normalized_laplacian().unwrap(), &array![[1.,-s,0.],[-s,1.,-s],[0.,-s,1.]],1e-12);
}

#[test]
fn spectral_affinity_matches_feature_knn_route() {
    let x=array![[0.,0.],[1.,0.],[2.,0.],[3.,1.],[4.,1.]];
    let graph=KnnGraph::from_data(x.view(),2).unwrap();
    let mut a=SpectralEmbedding::new().n_neighbors(2).n_components(2);
    let mut b=SpectralEmbedding::new().n_components(2);
    let ya=a.fit_transform(x.view()).unwrap();
    let yb=b.fit_transform_affinity(graph.affinity().view()).unwrap();
    close(&ya,&yb,1e-12);
    close(a.embedding().unwrap(),&ya,1e-12);
    close(a.affinity().unwrap(),graph.affinity(),1e-12);
}

#[test]
fn isomap_complete_grid_preserves_euclidean_distances() {
    // sklearn test_isomap_simple_grid uses this full-neighborhood contract.
    let x=Array2::from_shape_fn((9,2),|(i,j)| if j==0 {(i/3)as f64}else{(i%3)as f64});
    let mut model=Isomap::new().n_neighbors(8).n_components(2);
    let y=model.fit_transform(x.view()).unwrap();
    close(&distances(&x), &distances(&y),1e-9);
    close(model.geodesic_distances().unwrap(), &distances(&x),1e-12);
    close(model.embedding().unwrap(),&y,1e-12);
    assert!(model.eigenvalues().unwrap()[0]>0.);
}

#[test]
fn isomap_follows_bent_path_not_euclidean_shortcuts() {
    // Zig-zag chain where k=1 union forms a connected path of lengths 1,2,3.
    let x=array![[0.,0.],[1.,0.],[1.,2.],[4.,2.]];
    // Each later point picks its predecessor, so the union is a path.
    let mut iso=Isomap::new().n_neighbors(1).n_components(1);
    let y=iso.fit_transform(x.view()).unwrap();
    let expected=array![[0.,1.,3.,6.],[1.,0.,2.,5.],[3.,2.,0.,3.],[6.,5.,3.,0.]];
    close(iso.geodesic_distances().unwrap(),&expected,1e-12);
    close(&distances(&y),&expected,1e-9);
}

#[test]
fn disconnected_graphs_are_explicit_errors() {
    let x=array![[0.],[1.],[10.],[11.]];
    assert!(matches!(Isomap::new().n_neighbors(1).fit_transform(x.view()),Err(ManifoldError::DisconnectedGraph)));
    assert!(matches!(SpectralEmbedding::new().n_neighbors(1).fit_transform(x.view()),Err(ManifoldError::DisconnectedGraph)));
    let affinity=array![[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]];
    assert!(matches!(SpectralEmbedding::new().n_components(1).fit_transform_affinity(affinity.view()),Err(ManifoldError::DisconnectedGraph)));
}

#[test]
fn duplicates_and_two_samples_are_supported() {
    let x=Array2::<f64>::zeros((4,2));
    let y=Isomap::new().n_neighbors(3).n_components(2).fit_transform(x.view()).unwrap();
    assert!(y.iter().all(|v|*v==0.));
    let z=SpectralEmbedding::new().n_neighbors(3).fit_transform(x.view()).unwrap();
    assert!(z.iter().all(|v|v.is_finite()));
    let x=array![[0.],[2.]];
    let y=Isomap::new().n_neighbors(1).n_components(1).fit_transform(x.view()).unwrap();
    assert!((distances(&y)[[0,1]]-2.).abs()<1e-12);
    let y=SpectralEmbedding::new().n_neighbors(1).n_components(1).fit_transform(x.view()).unwrap();
    assert!((y[[0,0]].abs()-1.0/2.0_f64.sqrt()).abs()<1e-12);
}

#[test]
fn validation_and_failed_fit_preserve_previous_result() {
    let x=array![[0.],[1.],[3.]];
    for k in [0,3] {
        assert!(KnnGraph::from_data(x.view(),k).is_err());
    }
    for d in [0,3] {
        assert!(SpectralEmbedding::new().n_neighbors(2).n_components(d).fit_transform(x.view()).is_err());
    }
    assert!(Isomap::new().n_neighbors(2).n_components(0).fit_transform(x.view()).is_err());
    assert!(KnnGraph::from_data(Array2::<f64>::zeros((0,2)).view(),1).is_err());
    assert!(KnnGraph::from_data(Array2::<f64>::zeros((3,0)).view(),1).is_err());
    let bad=array![[0.],[f64::NAN],[2.]];
    assert!(KnnGraph::from_data(bad.view(),1).is_err());
    let huge=array![[-f64::MAX],[f64::MAX]];
    assert!(KnnGraph::from_data(huge.view(),1).is_err());
    let mut s=SpectralEmbedding::new().n_neighbors(2).n_components(1);
    let prev=s.fit_transform(x.view()).unwrap();
    assert!(s.fit_transform(bad.view()).is_err());
    close(s.embedding().unwrap(), &prev,1e-14);
    let mut iso=Isomap::new().n_neighbors(2).n_components(1);
    let prev=iso.fit_transform(x.view()).unwrap();
    assert!(iso.fit_transform(bad.view()).is_err());
    close(iso.embedding().unwrap(),&prev,1e-14);
}

#[test]
fn affinity_validation_rejects_nonsymmetric_negative_nonfinite_and_self_edges() {
    for a in [array![[0.,1.],[0.,0.]],array![[0.,-1.],[-1.,0.]],array![[0.,f64::NAN],[f64::NAN,0.]],array![[1.,1.],[1.,0.]]] {
        assert!(SpectralEmbedding::new().n_components(1).fit_transform_affinity(a.view()).is_err());
    }
    assert!(SpectralEmbedding::new().fit_transform_affinity(Array2::<f64>::zeros((3,2)).view()).is_err());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn isomap_complete_graph_isometry_and_permutation(
        pts in prop::collection::vec((-5.0f64..5.0,-5.0f64..5.0),3..10),
        offset in -100.0f64..100.0,
        scale in 0.1f64..10.0,
    ) {
        let n=pts.len();
        let x=Array2::from_shape_fn((n,2),|(i,j)|if j==0 {pts[i].0}else{pts[i].1});
        let transformed=Array2::from_shape_fn((n,2),|(i,j)| if j==0 {-x[[n-1-i,1]]*scale+offset}else{x[[n-1-i,0]]*scale-offset});
        let y=Isomap::new().n_neighbors(n-1).n_components(2).fit_transform(transformed.view()).unwrap();
        let dx=distances(&x); let dy=distances(&y);
        for i in 0..n {for j in 0..n {prop_assert!((dy[[i,j]]-scale*dx[[n-1-i,n-1-j]]).abs()<1e-7);}}
    }
    #[test]
    fn spectral_knn_translation_rotation_scale_invariance(
        gaps in prop::collection::vec(0.5f64..2.0,4..10),
        scale in 0.1f64..10.0,
        offset in -100.0f64..100.0,
    ) {
        let n=gaps.len(); let mut cumulative=0.;
        let x=Array2::from_shape_vec((n,1),gaps.iter().map(|v|{cumulative+=v;cumulative}).collect()).unwrap();
        let transformed=x.mapv(|v|-v*scale+offset);
        let a=KnnGraph::from_data(x.view(),2).unwrap();
        let b=KnnGraph::from_data(transformed.view(),2).unwrap();
        prop_assert_eq!(a.affinity(),b.affinity());
        let mut model=SpectralEmbedding::new().n_neighbors(2).n_components(2);
        if let Ok(y)=model.fit_transform(x.view()) {
            let vals=model.eigenvalues().unwrap();
            prop_assert!(vals[0]>=-1e-10 && vals[0]<=vals[1] && vals[1]<=2.0+1e-10);
            prop_assert!(y.iter().all(|v|v.is_finite()));
        }
    }
}

#[test]
fn isomap_heldout_transform_matches_line_geometry_and_training_projection() {
    let x=array![[0.],[1.],[3.],[6.]];
    let mut model=Isomap::new().n_neighbors(2).n_components(1);
    let y=model.fit_transform(x.view()).unwrap();
    close(&model.transform(x.view()).unwrap(),&y,1e-9);
    let held=array![[2.],[4.]];
    let projected=model.transform(held.view()).unwrap();
    assert!((distances(&projected)[[0,1]]-2.).abs()<1e-9);
    // Coordinates live in the training model's mean-centered frame (mean=2.5).
    assert!((projected[[0,0]].abs()-0.5).abs()<1e-9);
    assert!((projected[[1,0]].abs()-1.5).abs()<1e-9);
    assert!(model.transform(array![[1.,2.]].view()).is_err());
    assert!(model.transform(array![[f64::NAN]].view()).is_err());
    assert!(Isomap::new().transform(held.view()).is_err());
    assert_eq!(model.transform(Array2::<f64>::zeros((0,1)).view()).unwrap().dim(),(0,1));
}
