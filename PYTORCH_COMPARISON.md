# PyTorch API Comparison

How rust-lm's indexing, scatter, and masking operations compare with their PyTorch equivalents.

## Summary

| Operation      | rust-lm signature                                         | Matches PyTorch | Notes                                        | Tests                       |
|----------------|-----------------------------------------------------------|-----------------|----------------------------------------------|-----------------------------|
| `index_add`    | `index_add(dim, index, source)`                           | Yes             | No `alpha` parameter                         | `index_add_copy_tests.rs`   |
| `index_copy`   | `index_copy(dim, index, source)`                          | Yes             | On duplicate indices, the last write wins    | `index_add_copy_tests.rs`   |
| `copy_slice`   | `copy_slice(dim, start, source)`                          | n/a             | rust-lm only; contiguous slice update        | `index_add_copy_tests.rs`   |
| `gather`       | `gather(dim, index)`                                      | Yes             |                                              | `gather_index_tests.rs`     |
| `index_select` | `index_select(dim, index)`                                | Yes             |                                              | `gather_index_tests.rs`     |
| `masked_fill`  | `masked_fill(mask, value)`                                | Yes             | Mask is `f32` (non-zero = true), not `bool`  | `search_mask_tests.rs`      |
| `topk`         | `topk(k, dim, largest, sorted)`                           | Yes             | Returns `(values, indices)`                  | `topk_tests.rs`             |
| `expand`       | `expand(shape)`                                           | Yes             | Zero-copy view; `-1` keeps a dimension       | `search_mask_tests.rs`      |

General differences from PyTorch:

- All operations return a new tensor through copy-on-write. There are no in-place `_` variants.
- Index tensors are float tensors whose values are integral (for example `0.0, 2.0`). They are not `LongTensor`.

---

## index_add

Accumulates `source` into the input at the positions given by `index` along `dim`.

**PyTorch**

```python
torch.index_add(input, dim, index, source, *, alpha=1, out=None) -> Tensor
```

```python
x = torch.zeros(5, 3)
index = torch.tensor([0, 2, 1])
source = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
x.index_add(0, index, source)
# row 0 = [1, 2, 3], row 1 = [7, 8, 9], row 2 = [4, 5, 6]
```

**rust-lm**

```rust
pub fn index_add(&self, dim: i32, index: &Tensor, source: &Tensor) -> Result<Tensor>
```

```rust
let x       = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], Shape::new(vec![5]), Device::Cpu)?;
let indices = Tensor::from_vec(vec![0.0, 2.0, 4.0],           Shape::new(vec![3]), Device::Cpu)?;
let source  = Tensor::from_vec(vec![10.0, 20.0, 30.0],        Shape::new(vec![3]), Device::Cpu)?;
let result  = x.index_add(0, &indices, &source)?;
// [11.0, 2.0, 23.0, 4.0, 35.0]
```

- Duplicate indices accumulate, as in PyTorch.
- Works along any dimension.
- `alpha` is not supported. Scale `source` before the call instead.

## index_copy

Copies `source` into the input at the positions given by `index` along `dim`.

**PyTorch**

```python
torch.index_copy(input, dim, index, source, *, out=None) -> Tensor
torch.Tensor.index_copy_(dim, index, source) -> Tensor  # in-place
```

```python
a = torch.ones(4, 4)
t = torch.randn(2, 4)
a.index_copy_(0, torch.tensor([1, 3]), t)
# a[1] = t[0], a[3] = t[1]
```

**rust-lm**

```rust
pub fn index_copy(&self, dim: i32, index: &Tensor, source: &Tensor) -> Result<Tensor>
```

```rust
let x       = Tensor::from_vec(vec![0.0; 5],            Shape::new(vec![5]), Device::Cpu)?;
let indices = Tensor::from_vec(vec![1.0, 3.0, 0.0],     Shape::new(vec![3]), Device::Cpu)?;
let source  = Tensor::from_vec(vec![10.0, 20.0, 30.0],  Shape::new(vec![3]), Device::Cpu)?;
let result  = x.index_copy(0, &indices, &source)?;
// [30.0, 10.0, 0.0, 20.0, 0.0]
```

- Requires `source.size(dim) == index.numel()`.
- With duplicate indices, the last value wins.

## copy_slice (rust-lm only)

```rust
pub fn copy_slice(&self, dim: i32, start: usize, source: &Tensor) -> Result<Tensor>
```

Writes `source` into a contiguous range that starts at `start` along `dim`. It doesn't need an index tensor, which makes it the simpler and faster choice for sequential writes such as KV-cache updates.

## gather

Gathers values along `dim`. The output has the same shape as `index`.

**PyTorch**

```python
torch.gather(input, dim, index, *, out=None) -> Tensor
# dim == 0: out[i][j][k] = input[index[i][j][k]][j][k]
# dim == 1: out[i][j][k] = input[i][index[i][j][k]][k]
```

```python
t = torch.tensor([[1, 2], [3, 4]])
torch.gather(t, 1, torch.tensor([[0, 0], [1, 0]]))
# [[1, 1], [4, 3]]
```

**rust-lm**

```rust
pub fn gather(&self, dim: i32, index: &Tensor) -> Result<Tensor>
```

## index_select

Selects entries along `dim` using a 1-D `index`. The output matches the input except along `dim`, where its length is `len(index)`.

**PyTorch**

```python
torch.index_select(input, dim, index, *, out=None) -> Tensor
```

**rust-lm**

```rust
pub fn index_select(&self, dim: i32, index: &Tensor) -> Result<Tensor>
```

## masked_fill

Sets elements to `value` wherever `mask` is true. The mask must be broadcastable to the tensor's shape, and the common use is causal attention masks.

**PyTorch**

```python
torch.Tensor.masked_fill(mask, value) -> Tensor
```

```python
x = torch.tensor([1, 2, 3, 4])
x.masked_fill(torch.tensor([0, 1, 0, 1]).bool(), 0)
# [1, 0, 3, 0]
```

**rust-lm**

```rust
pub fn masked_fill(&self, mask: &Tensor, value: f32) -> Result<Tensor>
```

- The mask is an `f32` tensor in which any non-zero value counts as true. `bool` masks are not supported yet.

## topk

Returns the `k` largest (or smallest) elements along a dimension, together with their indices.

**PyTorch**

```python
torch.topk(input, k, dim=None, largest=True, sorted=True, *, out=None) -> (Tensor, LongTensor)
```

```python
x = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6])
torch.topk(x, 3)
# values = [9, 6, 5], indices = [5, 7, 4]
```

**rust-lm**

```rust
pub fn topk(&self, k: usize, dim: i32, largest: bool, sorted: bool) -> Result<(Tensor, Tensor)>
```

## expand

Returns a view in which singleton dimensions are broadcast to a larger size, using stride 0, without copying.

**PyTorch**

```python
torch.Tensor.expand(*sizes) -> Tensor
```

```python
x = torch.tensor([[1], [2], [3]])  # (3, 1)
x.expand(3, 4)                      # (3, 4)
```

**rust-lm**

```rust
pub fn expand(&self, shape: &[i64]) -> Result<Tensor>
```

- `-1` keeps that dimension's current size.

---

## Test coverage

Each operation is tested on:

- 1-D, 2-D, and 3-D tensors
- `dim = 0` and `dim = 1` (and higher where it applies)
- Edge cases: empty inputs, out-of-bounds indices, duplicate indices
- The autograd backward pass
- Explicit errors on GPU tensors where the GPU path isn't implemented

## Possible enhancements

- An `alpha` parameter for `index_add`
- In-place variants (`index_add_`, `index_copy_`, `masked_fill_`)
- A `bool` dtype for `masked_fill` masks
