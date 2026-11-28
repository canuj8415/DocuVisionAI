package docuvision;

import java.util.Random;
import java.util.function.DoubleUnaryOperator;

/**
 * Minimal dense matrix (row-major double[]) with the tensor operations a
 * neural network needs: creation, broadcasting add, matmul, transpose,
 * inner product, reshape and element-wise maps. No external libraries.
 */
public final class Matrix {
    public final int rows, cols;
    public final double[] data;

    public Matrix(int rows, int cols) {
        this.rows = rows;
        this.cols = cols;
        this.data = new double[rows * cols];
    }

    public static Matrix of(double[][] a) {
        Matrix m = new Matrix(a.length, a[0].length);
        for (int i = 0; i < m.rows; i++)
            for (int j = 0; j < m.cols; j++) m.set(i, j, a[i][j]);
        return m;
    }

    /** Gaussian N(0, std^2) entries from a seeded generator (reproducible). */
    public static Matrix randn(int rows, int cols, double std, Random rng) {
        Matrix m = new Matrix(rows, cols);
        for (int i = 0; i < m.data.length; i++) m.data[i] = rng.nextGaussian() * std;
        return m;
    }

    public double get(int i, int j) { return data[i * cols + j]; }

    public void set(int i, int j, double v) { data[i * cols + j] = v; }

    public Matrix copy() {
        Matrix m = new Matrix(rows, cols);
        System.arraycopy(data, 0, m.data, 0, data.length);
        return m;
    }

    /** C = A B, C_ij = sum_k A_ik B_kj (i-k-j loop order is cache friendly). */
    public Matrix matmul(Matrix b) {
        if (cols != b.rows) throw new IllegalArgumentException("shape mismatch " + shape() + " @ " + b.shape());
        Matrix c = new Matrix(rows, b.cols);
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < cols; k++) {
                double a = data[i * cols + k];
                for (int j = 0; j < b.cols; j++) c.data[i * b.cols + j] += a * b.data[k * b.cols + j];
            }
        return c;
    }

    public Matrix transpose() {
        Matrix t = new Matrix(cols, rows);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) t.set(j, i, get(i, j));
        return t;
    }

    /** Broadcasting add: (N x D) + (1 x D) adds the row vector to every row (bias). */
    public Matrix addRowVector(Matrix v) {
        if (v.rows != 1 || v.cols != cols) throw new IllegalArgumentException("need 1x" + cols);
        Matrix m = copy();
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) m.data[i * cols + j] += v.data[j];
        return m;
    }

    public Matrix add(Matrix o) { checkSame(o); Matrix m = copy(); for (int i = 0; i < data.length; i++) m.data[i] += o.data[i]; return m; }

    public Matrix sub(Matrix o) { checkSame(o); Matrix m = copy(); for (int i = 0; i < data.length; i++) m.data[i] -= o.data[i]; return m; }

    public Matrix hadamard(Matrix o) { checkSame(o); Matrix m = copy(); for (int i = 0; i < data.length; i++) m.data[i] *= o.data[i]; return m; }

    public Matrix scale(double s) { Matrix m = copy(); for (int i = 0; i < data.length; i++) m.data[i] *= s; return m; }

    public Matrix map(DoubleUnaryOperator f) { Matrix m = copy(); for (int i = 0; i < data.length; i++) m.data[i] = f.applyAsDouble(data[i]); return m; }

    /** Inner (Frobenius) product <A, B> = sum_ij A_ij B_ij; for vectors the dot product. */
    public double inner(Matrix o) { checkSame(o); double s = 0; for (int i = 0; i < data.length; i++) s += data[i] * o.data[i]; return s; }

    public double norm() { return Math.sqrt(inner(this)); }

    /** Column sums as a 1 x cols row vector (gradient of a broadcast bias). */
    public Matrix sumRows() {
        Matrix s = new Matrix(1, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) s.data[j] += get(i, j);
        return s;
    }

    /** Same data, new shape (row-major order is preserved; no copy of semantics). */
    public Matrix reshape(int r, int c) {
        if (r * c != data.length) throw new IllegalArgumentException("cannot reshape " + shape() + " to " + r + "x" + c);
        Matrix m = new Matrix(r, c);
        System.arraycopy(data, 0, m.data, 0, data.length);
        return m;
    }

    public String shape() { return rows + "x" + cols; }

    private void checkSame(Matrix o) {
        if (rows != o.rows || cols != o.cols) throw new IllegalArgumentException("shape mismatch " + shape() + " vs " + o.shape());
    }
}
