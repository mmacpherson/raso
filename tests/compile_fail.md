# What the API must not let you write

These are documentation tests, run by `cargo test`. `src/lib.rs` includes this file under
`#[cfg(doctest)]`.

Every case is a pair. The first block compiles. The second differs from it in one line and must not
compile. The pair matters: stable rustdoc accepts a `compile_fail` block that fails for any reason, so
without the compiling twin a renamed type or a typo would keep a case green. The error codes are checked
only by nightly rustdoc (`cargo +nightly test --doc`).

## Parameters have no out-of-sample methods

Using an estimator before fitting it cannot be written.

`transform` on `Pca`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `Pca`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let model = params.fit(x.view())?;
let _ = params.transform(x.view());
# Ok(())
# }
```

`inverse_transform` on `Pca`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let model = params.fit(x.view())?;
let _ = model.inverse_transform(x.view());
# Ok(())
# }
```

`inverse_transform` on `Pca`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let model = params.fit(x.view())?;
let _ = params.inverse_transform(x.view());
# Ok(())
# }
```

`transform` on `TruncatedSvd`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = TruncatedSvd::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `TruncatedSvd`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = TruncatedSvd::new();
let model = params.fit(x.view())?;
let _ = params.transform(x.view());
# Ok(())
# }
```

`inverse_transform` on `TruncatedSvd`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = TruncatedSvd::new();
let model = params.fit(x.view())?;
let _ = model.inverse_transform(x.view());
# Ok(())
# }
```

`inverse_transform` on `TruncatedSvd`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = TruncatedSvd::new();
let model = params.fit(x.view())?;
let _ = params.inverse_transform(x.view());
# Ok(())
# }
```

`transform` on `Ppca`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Ppca::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `Ppca`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Ppca::new();
let model = params.fit(x.view())?;
let _ = params.transform(x.view());
# Ok(())
# }
```

`inverse_transform` on `Ppca`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Ppca::new();
let model = params.fit(x.view())?;
let _ = model.inverse_transform(x.view());
# Ok(())
# }
```

`inverse_transform` on `Ppca`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Ppca::new();
let model = params.fit(x.view())?;
let _ = params.inverse_transform(x.view());
# Ok(())
# }
```

`observation_mean` on `Ppca`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Ppca::new();
let model = params.fit(x.view())?;
let _ = model.observation_mean(x.view());
# Ok(())
# }
```

`observation_mean` on `Ppca`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Ppca::new();
let model = params.fit(x.view())?;
let _ = params.observation_mean(x.view());
# Ok(())
# }
```

`transform` on `KernelPca`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = KernelPca::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `KernelPca`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = KernelPca::new();
let model = params.fit(x.view())?;
let _ = params.transform(x.view());
# Ok(())
# }
```

`transform` on `Isomap`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Isomap::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `Isomap`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Isomap::new();
let model = params.fit(x.view())?;
let _ = params.transform(x.view());
# Ok(())
# }
```

`transform` on `Umap`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Umap::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `Umap`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Umap::new();
let model = params.fit(x.view())?;
let _ = params.transform(x.view());
# Ok(())
# }
```

`transform` on `KMeans`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = KMeans::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `KMeans`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = KMeans::new();
let model = params.fit(x.view())?;
let _ = params.transform(x.view());
# Ok(())
# }
```

`predict` on `KMeans`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = KMeans::new();
let model = params.fit(x.view())?;
let _ = model.predict(x.view());
# Ok(())
# }
```

`predict` on `KMeans`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = KMeans::new();
let model = params.fit(x.view())?;
let _ = params.predict(x.view());
# Ok(())
# }
```

`predict` on `GaussianMixture`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = model.predict(x.view());
# Ok(())
# }
```

`predict` on `GaussianMixture`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = params.predict(x.view());
# Ok(())
# }
```

`predict_proba` on `GaussianMixture`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = model.predict_proba(x.view());
# Ok(())
# }
```

`predict_proba` on `GaussianMixture`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = params.predict_proba(x.view());
# Ok(())
# }
```

`score_samples` on `GaussianMixture`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = model.score_samples(x.view());
# Ok(())
# }
```

`score_samples` on `GaussianMixture`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = params.score_samples(x.view());
# Ok(())
# }
```

`aic` on `GaussianMixture`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = model.aic(x.view());
# Ok(())
# }
```

`aic` on `GaussianMixture`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = params.aic(x.view());
# Ok(())
# }
```

`bic` on `GaussianMixture`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = model.bic(x.view());
# Ok(())
# }
```

`bic` on `GaussianMixture`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = params.bic(x.view());
# Ok(())
# }
```

## Parameters have no fitted results

A result is read from the model that holds it.

`eigenvalues` on `Mds`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Mds::new();
let model = params.fit(x.view())?;
let _ = model.eigenvalues();
# Ok(())
# }
```

`eigenvalues` on `Mds`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Mds::new();
let model = params.fit(x.view())?;
let _ = params.eigenvalues();
# Ok(())
# }
```

`embedding` on `Tsne`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Tsne::new();
let model = params.fit(x.view())?;
let _ = model.embedding();
# Ok(())
# }
```

`embedding` on `Tsne`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Tsne::new();
let model = params.fit(x.view())?;
let _ = params.embedding();
# Ok(())
# }
```

`kl_divergence` on `Tsne`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Tsne::new();
let model = params.fit(x.view())?;
let _ = model.kl_divergence();
# Ok(())
# }
```

`kl_divergence` on `Tsne`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Tsne::new();
let model = params.fit(x.view())?;
let _ = params.kl_divergence();
# Ok(())
# }
```

`embedding` on `Pacmap`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pacmap::new();
let model = params.fit(x.view())?;
let _ = model.embedding();
# Ok(())
# }
```

`embedding` on `Pacmap`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pacmap::new();
let model = params.fit(x.view())?;
let _ = params.embedding();
# Ok(())
# }
```

`pairs` on `Pacmap`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pacmap::new();
let model = params.fit(x.view())?;
let _ = model.pairs();
# Ok(())
# }
```

`pairs` on `Pacmap`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pacmap::new();
let model = params.fit(x.view())?;
let _ = params.pairs();
# Ok(())
# }
```

`embedding` on `Umap`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Umap::new();
let model = params.fit(x.view())?;
let _ = model.embedding();
# Ok(())
# }
```

`embedding` on `Umap`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Umap::new();
let model = params.fit(x.view())?;
let _ = params.embedding();
# Ok(())
# }
```

`init_used` on `Umap`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Umap::new();
let model = params.fit(x.view())?;
let _ = model.init_used();
# Ok(())
# }
```

`init_used` on `Umap`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Umap::new();
let model = params.fit(x.view())?;
let _ = params.init_used();
# Ok(())
# }
```

`eigenvalues` on `KernelPca`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = KernelPca::new();
let model = params.fit(x.view())?;
let _ = model.eigenvalues();
# Ok(())
# }
```

`eigenvalues` on `KernelPca`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = KernelPca::new();
let model = params.fit(x.view())?;
let _ = params.eigenvalues();
# Ok(())
# }
```

`eigenvalues` on `Isomap`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Isomap::new();
let model = params.fit(x.view())?;
let _ = model.eigenvalues();
# Ok(())
# }
```

`eigenvalues` on `Isomap`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Isomap::new();
let model = params.fit(x.view())?;
let _ = params.eigenvalues();
# Ok(())
# }
```

`labels` on `Dbscan`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Dbscan::new();
let model = params.fit(x.view())?;
let _ = model.labels();
# Ok(())
# }
```

`labels` on `Dbscan`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Dbscan::new();
let model = params.fit(x.view())?;
let _ = params.labels();
# Ok(())
# }
```

`children` on `Agglomerative`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Agglomerative::new();
let model = params.fit(x.view())?;
let _ = model.children();
# Ok(())
# }
```

`children` on `Agglomerative`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Agglomerative::new();
let model = params.fit(x.view())?;
let _ = params.children();
# Ok(())
# }
```

## A model comes only from `fit`

No constructor and no default: there is no empty model.

`PcaModel::new`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<PcaModel> = None;
let _ = Pca::new();
# Ok(())
# }
```

`PcaModel::new`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<PcaModel> = None;
let _ = PcaModel::new();
# Ok(())
# }
```

`PcaModel::default`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<PcaModel> = None;
let _ = Pca::default();
# Ok(())
# }
```

`PcaModel::default`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<PcaModel> = None;
let _ = PcaModel::default();
# Ok(())
# }
```

`UmapModel::new`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<UmapModel> = None;
let _ = Umap::new();
# Ok(())
# }
```

`UmapModel::new`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<UmapModel> = None;
let _ = UmapModel::new();
# Ok(())
# }
```

`UmapModel::default`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<UmapModel> = None;
let _ = Umap::default();
# Ok(())
# }
```

`UmapModel::default`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<UmapModel> = None;
let _ = UmapModel::default();
# Ok(())
# }
```

`DbscanModel::new`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<DbscanModel> = None;
let _ = Dbscan::new();
# Ok(())
# }
```

`DbscanModel::new`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<DbscanModel> = None;
let _ = DbscanModel::new();
# Ok(())
# }
```

`DbscanModel::default`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<DbscanModel> = None;
let _ = Dbscan::default();
# Ok(())
# }
```

`DbscanModel::default`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<DbscanModel> = None;
let _ = DbscanModel::default();
# Ok(())
# }
```

`GaussianMixtureModel::new`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<GaussianMixtureModel> = None;
let _ = GaussianMixture::new();
# Ok(())
# }
```

`GaussianMixtureModel::new`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<GaussianMixtureModel> = None;
let _ = GaussianMixtureModel::new();
# Ok(())
# }
```

`GaussianMixtureModel::default`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<GaussianMixtureModel> = None;
let _ = GaussianMixture::default();
# Ok(())
# }
```

`GaussianMixtureModel::default`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<GaussianMixtureModel> = None;
let _ = GaussianMixtureModel::default();
# Ok(())
# }
```

`HdbscanModel::new`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<HdbscanModel> = None;
let _ = Hdbscan::new();
# Ok(())
# }
```

`HdbscanModel::new`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<HdbscanModel> = None;
let _ = HdbscanModel::new();
# Ok(())
# }
```

`HdbscanModel::default`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<HdbscanModel> = None;
let _ = Hdbscan::default();
# Ok(())
# }
```

`HdbscanModel::default`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _: Option<HdbscanModel> = None;
let _ = HdbscanModel::default();
# Ok(())
# }
```

Reading an HDBSCAN result as a field:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Hdbscan::new();
let model = params.fit(x.view())?;
let _ = model.labels();
# Ok(())
# }
```

Reading an HDBSCAN result as a field, rejected:

```compile_fail,E0616
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Hdbscan::new();
let model = params.fit(x.view())?;
let _ = &model.labels;
# Ok(())
# }
```

## Transductive models do not extend to new data



`transform` on `MdsModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Mds::new();
let model = params.fit(x.view())?;
let _ = model.embedding();
# Ok(())
# }
```

`transform` on `MdsModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Mds::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `SpectralEmbeddingModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = SpectralEmbedding::new();
let model = params.fit(x.view())?;
let _ = model.embedding();
# Ok(())
# }
```

`transform` on `SpectralEmbeddingModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = SpectralEmbedding::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `TsneModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Tsne::new();
let model = params.fit(x.view())?;
let _ = model.embedding();
# Ok(())
# }
```

`transform` on `TsneModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Tsne::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`transform` on `PacmapModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pacmap::new();
let model = params.fit(x.view())?;
let _ = model.embedding();
# Ok(())
# }
```

`transform` on `PacmapModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pacmap::new();
let model = params.fit(x.view())?;
let _ = model.transform(x.view());
# Ok(())
# }
```

`predict` on `DbscanModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Dbscan::new();
let model = params.fit(x.view())?;
let _ = model.labels();
# Ok(())
# }
```

`predict` on `DbscanModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Dbscan::new();
let model = params.fit(x.view())?;
let _ = model.predict(x.view());
# Ok(())
# }
```

`predict` on `AgglomerativeModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Agglomerative::new();
let model = params.fit(x.view())?;
let _ = model.labels();
# Ok(())
# }
```

`predict` on `AgglomerativeModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Agglomerative::new();
let model = params.fit(x.view())?;
let _ = model.predict(x.view());
# Ok(())
# }
```

`predict` on `HdbscanModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Hdbscan::new();
let model = params.fit(x.view())?;
let _ = model.labels();
# Ok(())
# }
```

`predict` on `HdbscanModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Hdbscan::new();
let model = params.fit(x.view())?;
let _ = model.predict(x.view());
# Ok(())
# }
```

## Settings cannot change after fitting



A setter on `PcaModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let model = params.fit(x.view())?;
let _ = params.n_components(1);
# Ok(())
# }
```

A setter on `PcaModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let model = params.fit(x.view())?;
let _ = model.n_components(1);
# Ok(())
# }
```

A setter on `GaussianMixtureModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = params.covariance_type(CovarianceType::Spherical);
# Ok(())
# }
```

A setter on `GaussianMixtureModel`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = GaussianMixture::new();
let model = params.fit(x.view())?;
let _ = model.covariance_type(CovarianceType::Spherical);
# Ok(())
# }
```

## A failed fit yields no model

The result must be handled before anything fitted is reachable.

A fitted accessor on the `Result` of `fit`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let _ = params.fit(x.view())?.components();
# Ok(())
# }
```

A fitted accessor on the `Result` of `fit`, rejected:

```compile_fail,E0599
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let _ = params.fit(x.view()).components();
# Ok(())
# }
```

## Parameters are not `Copy`

`Copy` would be a semver promise that forbids adding an owned setting later.

Using `Pca` after moving it:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let moved = params;
let _ = (moved.fit(x.view())?, 0);
# Ok(())
# }
```

Using `Pca` after moving it, rejected:

```compile_fail,E0382
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Pca::new();
let moved = params;
let _ = (moved.fit(x.view())?, params);
# Ok(())
# }
```

Using `Umap` after moving it:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Umap::new();
let moved = params;
let _ = (moved.fit(x.view())?, 0);
# Ok(())
# }
```

Using `Umap` after moving it, rejected:

```compile_fail,E0382
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let params = Umap::new();
let moved = params;
let _ = (moved.fit(x.view())?, params);
# Ok(())
# }
```

## Hidden internals have one path

The modules behind `__internal` are private.

The old path of `knn_search`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
use raso::__internal::knn_search;
# Ok(())
# }
```

The old path of `knn_search`, rejected:

```compile_fail,E0603
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
use raso::projection::umap::nn::knn_search;
# Ok(())
# }
```

The old path of `joint_probabilities`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
use raso::__internal::joint_probabilities;
# Ok(())
# }
```

The old path of `joint_probabilities`, rejected:

```compile_fail,E0603
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
use raso::projection::tsne::affinity::joint_probabilities;
# Ok(())
# }
```

The old path of `phase_weights`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
use raso::__internal::phase_weights;
# Ok(())
# }
```

The old path of `phase_weights`, rejected:

```compile_fail,E0603
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
use raso::projection::pacmap::phase_weights;
# Ok(())
# }
```

## HDBSCAN results are ndarray arrays, like the other clusterers

The labels of `HdbscanModel` are an `Array1<i32>`, as for `KMeansModel`, `DbscanModel` and
`AgglomerativeModel`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let model = Hdbscan::new().min_cluster_size(2).fit(x.view())?;
let _: &ndarray::Array1<i32> = model.labels();
# Ok(())
# }
```

The slice type it had before this change, rejected:

```compile_fail,E0308
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let model = Hdbscan::new().min_cluster_size(2).fit(x.view())?;
let _: &[i32] = model.labels();
# Ok(())
# }
```

## Array results of the other models are ndarray arrays too

The PPCA likelihood history is an `Array1<f64>`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let model = Ppca::new().n_components(1).fit(x.view())?;
let _: &ndarray::Array1<f64> = model.log_likelihood_history();
# Ok(())
# }
```

The slice type it had before this change, rejected:

```compile_fail,E0308
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let model = Ppca::new().n_components(1).fit(x.view())?;
let _: &[f64] = model.log_likelihood_history();
# Ok(())
# }
```

PaCMAP's pairs are `(m, 2)` arrays read through getters:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let model = Pacmap::new().n_neighbors(1).num_iters([1, 0, 0]).fit(x.view())?;
let _: &ndarray::Array2<usize> = model.pairs().neighbors();
# Ok(())
# }
```

The public field they used to be, rejected:

```compile_fail,E0616
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let model = Pacmap::new().n_neighbors(1).num_iters([1, 0, 0]).fit(x.view())?;
let _ = &model.pairs().neighbors;
# Ok(())
# }
```

## Progress observers

An observer must say whether to go on. A closure that returns nothing cannot be written, so a stop
request cannot be forgotten.

An observer returns `ControlFlow`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |_| ControlFlow::Continue(()));
# Ok(())
# }
```

One that returns `()`, rejected:

```compile_fail,E0308
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |_| ());
# Ok(())
# }
```

One that returns `ControlFlow`, from a condition:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |p| if p.step > 3 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) });
# Ok(())
# }
```

One that returns the condition as a `bool`, rejected:

```compile_fail,E0308
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |p| p.step > 3);
# Ok(())
# }
```

`Progress` can be read and copied:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |p| {
    let _copy: Progress = *p;
    ControlFlow::Continue(())
});
# Ok(())
# }
```

It cannot be built outside the crate, so fields can be added:

```compile_fail,E0639
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |p| {
    let _copy: Progress = Progress { step: 0, ..*p };
    ControlFlow::Continue(())
});
# Ok(())
# }
```

A match on `Phase` needs a wildcard:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |p| {
    let _: u8 = match p.phase {
        Phase::Neighbors => 0,
        Phase::Affinities => 0,
        Phase::Initialization => 0,
        Phase::Optimization => 0,
        Phase::Eigensolver => 0,
        Phase::ShortestPaths => 0,
        Phase::Tree => 0,
        Phase::Expansion => 0,
        _ => 1,
    };
    ControlFlow::Continue(())
});
# Ok(())
# }
```

Naming every phase of today is not enough:

```compile_fail,E0004
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |p| {
    let _: u8 = match p.phase {
        Phase::Neighbors => 0,
        Phase::Affinities => 0,
        Phase::Initialization => 0,
        Phase::Optimization => 0,
        Phase::Eigensolver => 0,
        Phase::ShortestPaths => 0,
        Phase::Tree => 0,
        Phase::Expansion => 0,
    };
    ControlFlow::Continue(())
});
# Ok(())
# }
```

So does a match on `Total`:

```no_run
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |p| {
    let _: u8 = match p.total {
        Total::Exact(_) => 0,
        Total::AtMost(_) => 0,
        Total::Unknown => 0,
        _ => 1,
    };
    ControlFlow::Continue(())
});
# Ok(())
# }
```

Naming every kind of today is not enough:

```compile_fail,E0004
# use ndarray::array;
# use raso::cluster::*;
# use raso::projection::*;
# use raso::{Phase, Progress, Total};
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let _ = Pca::new().fit_with(x.view(), |p| {
    let _: u8 = match p.total {
        Total::Exact(_) => 0,
        Total::AtMost(_) => 0,
        Total::Unknown => 0,
    };
    ControlFlow::Continue(())
});
# Ok(())
# }
```

The observer needs neither `Send` nor `'static`: it runs on the calling thread and is not kept.

```no_run
# use ndarray::array;
# use raso::projection::*;
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let seen = std::rc::Rc::new(std::cell::Cell::new(0));
let inside = std::rc::Rc::clone(&seen);
Pca::new().fit_with(x.view(), move |_| {
    inside.set(inside.get() + 1);
    ControlFlow::Continue(())
})?;
let mut events = Vec::new();
Pca::new().fit_with(x.view(), |p| {
    events.push(p.step);
    ControlFlow::Continue(())
})?;
println!("{} {}", seen.get(), events.len());
# Ok(())
# }
```

While the observer holds its captures mutably, the caller cannot also read them:

```no_run
# use ndarray::array;
# use raso::projection::*;
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let mut events = 0;
let before = events;
Pca::new().fit_with(x.view(), |_| {
    events += 1;
    ControlFlow::Continue(())
})?;
println!("{before} {events}");
# Ok(())
# }
```

Reading the count inside the same call, rejected:

```compile_fail,E0502
# use ndarray::array;
# use raso::projection::*;
# use std::ops::ControlFlow;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let x = array![[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 1.0]];
let mut events = 0;
let before = &events;
Pca::new().fit_with(x.view(), |_| {
    events += 1;
    ControlFlow::Continue(())
})?;
println!("{before} {events}");
# Ok(())
# }
```
