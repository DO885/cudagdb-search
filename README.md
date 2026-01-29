# cudagdb-search

CUDA-GDBを使用したバッファオーバーフローのデバッグ支援ツール

## 使用方法

デバッグ対象のプログラムを`-G`オプション付きでコンパイルします。

```
nvcc -G matrix_mul.cu -o matrix_mul
```

CUDA-GDBを起動します。

```
cuda-gdb matrix_mul
```

`cudagdb_search.py`（二分探索）もしくは`cudagdb_search_linear.py`（線形探索）を読み込みます。

```
(cuda-gdb) source cudagdb_search.py
```

デバッグ対象のカーネルの名前と、読み取り専用のメモリを指定して、ツールを起動します。

```
(cuda-gdb) cudagdb_search MatrixMulKernel B.elements[0]@256 C.elements[0]@128
```

カーネル中で`B.elements[0]@256`が書き換えられたことが示されます。

```
Modified expressions: ['B.elements[0]@256']
```

探索が完了すると、カーネルの実行パスと、書き換えが発生した箇所が提示されます。

```
...
>> CalculateProduct(Matrix, Matrix, int, int) (64)
<< CalculateProduct(Matrix, Matrix, int, int) (64)
>> CalculateProduct(Matrix, Matrix, int, int) (65)
<< CalculateProduct(Matrix, Matrix, int, int) (65)
    Expression modified: B.elements[0]@256
>> CalculateProduct(Matrix, Matrix, int, int) (66)
<< CalculateProduct(Matrix, Matrix, int, int) (66)
>> CalculateProduct(Matrix, Matrix, int, int) (67)
<< CalculateProduct(Matrix, Matrix, int, int) (67)
...
```

デバッガ上で`B.elements[0]@256`の書き換えが発生した直前の箇所（この場合、関数`CalculateProduct`の65回目のリターン）にジャンプします。

```
jump_to_error B.elements[0]@256
```

デバッグを行い、エラーの原因を特定します（この場合、`i * A.width + j`が誤って`i * A.height + j`となっています）。

```
CUDA thread hit Breakpoint 35, 0x00007fffd72750f0 in CalculateProduct (B=..., C=..., row=8, col=1) at src/matrix_mul.cu:14
14          return value;
(cuda-gdb) step
MatrixMulKernel<<<(1,1,1),(1,1,1)>>> (A=..., B=..., C=...) at src/matrix_mul.cu:21
21                  int index = i * A.height + j;
(cuda-gdb) info locals
product = 144
index = <optimized out>
j = 0
i = 8
(cuda-gdb) info args
A = {width = 8, height = 16, elements = 0x7fffd1600000}
B = {width = 16, height = 16, elements = 0x7fffd1600200}
C = {width = 8, height = 16, elements = 0x7fffd1600600}
(cuda-gdb) step
22                  A.elements[index] = product;
(cuda-gdb) print index
$1 = 128
```
