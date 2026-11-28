package docuvision;

import java.util.Random;

/**
 * One-hidden-layer MLP: H = g(X W1 + b1), P = softmax(H W2 + b2), loss = mean cross-entropy.
 * Backprop: dZ2 = (P - Y)/N, dW2 = H^T dZ2, db2 = colsum(dZ2),
 *           dZ1 = (dZ2 W2^T) * g'(Z1), dW1 = X^T dZ1, db1 = colsum(dZ1).
 * Parameters are kept in an array {W1, b1, W2, b2} so optimisers can treat them uniformly.
 */
public final class MLP {
    public final String activation;   // "sigmoid" or "tanh"
    public Matrix[] params;

    public MLP(int in, int hidden, int out, String activation, long seed) {
        if (!activation.equals("sigmoid") && !activation.equals("tanh")) throw new IllegalArgumentException(activation);
        this.activation = activation;
        Random rng = new Random(seed);
        // Xavier/Glorot normal initialisation: std = sqrt(2 / (fan_in + fan_out))
        params = new Matrix[]{
                Matrix.randn(in, hidden, Math.sqrt(2.0 / (in + hidden)), rng), new Matrix(1, hidden),
                Matrix.randn(hidden, out, Math.sqrt(2.0 / (hidden + out)), rng), new Matrix(1, out)};
    }

    /** Result of a forward+backward pass. */
    public record LossGrad(double loss, Matrix[] grads) {}

    private double g(double z) { return activation.equals("tanh") ? Math.tanh(z) : 1.0 / (1.0 + Math.exp(-z)); }

    /** g'(z) written in terms of a = g(z). */
    private double dgFromA(double a) { return activation.equals("tanh") ? 1 - a * a : a * (1 - a); }

    static Matrix softmax(Matrix z) {
        Matrix p = new Matrix(z.rows, z.cols);
        for (int i = 0; i < z.rows; i++) {
            double max = Double.NEGATIVE_INFINITY, sum = 0;
            for (int j = 0; j < z.cols; j++) max = Math.max(max, z.get(i, j));
            for (int j = 0; j < z.cols; j++) { double e = Math.exp(z.get(i, j) - max); p.set(i, j, e); sum += e; }
            for (int j = 0; j < z.cols; j++) p.set(i, j, p.get(i, j) / sum);
        }
        return p;
    }

    public Matrix predictProba(Matrix x, Matrix[] p) {
        Matrix h = x.matmul(p[0]).addRowVector(p[1]).map(this::g);
        return softmax(h.matmul(p[2]).addRowVector(p[3]));
    }

    public double loss(Matrix x, int[] y, Matrix[] p) {
        Matrix prob = predictProba(x, p);
        double l = 0;
        for (int i = 0; i < y.length; i++) l -= Math.log(prob.get(i, y[i]) + 1e-12);
        return l / y.length;
    }

    public LossGrad lossAndGrads(Matrix x, int[] y, Matrix[] p) {
        int n = y.length;
        Matrix h = x.matmul(p[0]).addRowVector(p[1]).map(this::g);
        Matrix prob = softmax(h.matmul(p[2]).addRowVector(p[3]));
        double loss = 0;
        Matrix dz2 = prob.copy();
        for (int i = 0; i < n; i++) {
            loss -= Math.log(prob.get(i, y[i]) + 1e-12);
            dz2.set(i, y[i], dz2.get(i, y[i]) - 1);     // P - Y
        }
        dz2 = dz2.scale(1.0 / n);
        Matrix dW2 = h.transpose().matmul(dz2);
        Matrix db2 = dz2.sumRows();
        Matrix dz1 = dz2.matmul(p[2].transpose()).hadamard(h.map(this::dgFromA));
        Matrix dW1 = x.transpose().matmul(dz1);
        Matrix db1 = dz1.sumRows();
        return new LossGrad(loss / n, new Matrix[]{dW1, db1, dW2, db2});
    }

    public double accuracy(Matrix x, int[] y) {
        Matrix prob = predictProba(x, params);
        int ok = 0;
        for (int i = 0; i < y.length; i++) {
            int best = 0;
            for (int j = 1; j < prob.cols; j++) if (prob.get(i, j) > prob.get(i, best)) best = j;
            if (best == y[i]) ok++;
        }
        return (double) ok / y.length;
    }

    public int numParameters() {
        int s = 0;
        for (Matrix m : params) s += m.data.length;
        return s;
    }
}
