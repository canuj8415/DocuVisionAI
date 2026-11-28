package docuvision;

import java.util.Random;

/**
 * Java baseline demo.
 *   java -cp out docuvision.Main        -> train on XOR and a 3-class 2-D dataset, run gradient checks
 *   java -cp out docuvision.Main test   -> self-tests, exit code 1 on any failure
 */
public final class Main {
    private Main() {}

    /** Three overlapping Gaussian blobs, 100 points each, fixed seed. Returns {X, y} via holder arrays. */
    static Object[] blobs(long seed) {
        double[][] centers = {{0, 0}, {2.5, 2.5}, {0, 3.5}};
        Random rng = new Random(seed);
        int n = 300;
        Matrix x = new Matrix(n, 2);
        int[] y = new int[n];
        for (int i = 0; i < n; i++) {
            int c = i % 3;
            x.set(i, 0, centers[c][0] + 0.8 * rng.nextGaussian());
            x.set(i, 1, centers[c][1] + 0.8 * rng.nextGaussian());
            y[i] = c;
        }
        return new Object[]{x, y};
    }

    static Matrix rowsOf(Matrix x, int[] idx) {
        Matrix m = new Matrix(idx.length, x.cols);
        for (int i = 0; i < idx.length; i++)
            for (int j = 0; j < x.cols; j++) m.set(i, j, x.get(idx[i], j));
        return m;
    }

    static int[] range(int from, int to) {
        int[] r = new int[to - from];
        for (int i = 0; i < r.length; i++) r[i] = from + i;
        return r;
    }

    static int[] pick(int[] y, int[] idx) {
        int[] r = new int[idx.length];
        for (int i = 0; i < idx.length; i++) r[i] = y[idx[i]];
        return r;
    }

    /** Mini-batch training (batchSize >= n => full batch). Returns final full-data loss. */
    static double train(MLP m, Matrix x, int[] y, Optimizers.Optimizer opt, int epochs, int batchSize,
                        long seed, int printEvery) {
        Random rng = new Random(seed);
        int n = y.length;
        int[] order = range(0, n);
        for (int e = 1; e <= epochs; e++) {
            for (int i = n - 1; i > 0; i--) { int j = rng.nextInt(i + 1); int t = order[i]; order[i] = order[j]; order[j] = t; }
            for (int s = 0; s < n; s += batchSize) {
                int[] idx = java.util.Arrays.copyOfRange(order, s, Math.min(s + batchSize, n));
                Matrix xb = rowsOf(x, idx);
                int[] yb = pick(y, idx);
                opt.step(m.params, p -> m.lossAndGrads(xb, yb, p));
            }
            if (printEvery > 0 && (e % printEvery == 0 || e == 1))
                System.out.printf("  epoch %4d  loss %.6f%n", e, m.loss(x, y, m.params));
        }
        return m.loss(x, y, m.params);
    }

    static Matrix xorX() { return Matrix.of(new double[][]{{0, 0}, {0, 1}, {1, 0}, {1, 1}}); }

    static final int[] XOR_Y = {0, 1, 1, 0};

    public static void main(String[] args) {
        if (args.length > 0 && args[0].equals("test")) System.exit(selfTest() ? 0 : 1);

        System.out.println("=== DocuVision Java baseline: from-scratch MLP ===");
        System.out.println("\n[1] Gradient check (central differences, eps=1e-5)");
        Random rng = new Random(0);
        Matrix gx = Matrix.randn(6, 3, 1.0, rng);
        int[] gy = {0, 1, 2, 1, 0, 2};
        for (String act : new String[]{"sigmoid", "tanh"}) {
            MLP m = new MLP(3, 5, 3, act, 1);
            System.out.printf("  %-7s max relative error = %.3e%n", act, GradientCheck.maxRelativeError(m, gx, gy, 1e-5));
        }

        System.out.println("\n[2] XOR, MLP 2-4-2 tanh, Momentum lr=0.5 mu=0.9, full batch, 300 epochs");
        MLP xor = new MLP(2, 4, 2, "tanh", 0);
        train(xor, xorX(), XOR_Y, new Optimizers.Momentum(0.5, 0.9, false), 300, 4, 0, 30);
        System.out.printf("  XOR accuracy = %.2f (params=%d)%n", xor.accuracy(xorX(), XOR_Y), xor.numParameters());

        System.out.println("\n[3] 3-class blobs (300 pts, 240 train / 60 test), MLP 2-16-3, mini-batch 16, 30 epochs");
        Object[] d = blobs(42);
        Matrix x = (Matrix) d[0];
        int[] y = (int[]) d[1];
        int[] tr = range(0, 240), te = range(240, 300);
        Matrix xtr = rowsOf(x, tr), xte = rowsOf(x, te);
        int[] ytr = pick(y, tr), yte = pick(y, te);
        java.util.List<java.util.function.Supplier<Optimizers.Optimizer>> opts = java.util.List.of(
                () -> new Optimizers.SGD(0.1), () -> new Optimizers.Momentum(0.1, 0.9, false),
                () -> new Optimizers.Momentum(0.1, 0.9, true));
        for (var make : opts) {
            for (String act : new String[]{"sigmoid", "tanh"}) {
                Optimizers.Optimizer opt = make.get();   // fresh velocity state per run
                System.out.println(" " + opt.name() + ", " + act + " (loss per epoch):");
                MLP m = new MLP(2, 16, 3, act, 0);
                double l = train(m, xtr, ytr, opt, 30, 16, 0, 1);
                System.out.printf("  -> final train loss %.4f, train acc %.3f, test acc %.3f%n",
                        l, m.accuracy(xtr, ytr), m.accuracy(xte, yte));
            }
        }
    }

    static boolean check(boolean ok, String what) {
        System.out.println((ok ? "PASS " : "FAIL ") + what);
        return ok;
    }

    static boolean selfTest() {
        boolean ok = true;
        Matrix a = Matrix.of(new double[][]{{1, 2}, {3, 4}});
        Matrix b = Matrix.of(new double[][]{{5, 6}, {7, 8}});
        Matrix c = a.matmul(b);
        ok &= check(c.get(0, 0) == 19 && c.get(0, 1) == 22 && c.get(1, 0) == 43 && c.get(1, 1) == 50, "matmul");
        ok &= check(a.transpose().get(0, 1) == 3, "transpose");
        ok &= check(a.inner(b) == 70, "inner product");
        Matrix bc = a.addRowVector(Matrix.of(new double[][]{{10, 20}}));
        ok &= check(bc.get(1, 0) == 13 && bc.get(1, 1) == 24, "broadcast add");
        Matrix r = a.reshape(1, 4);
        ok &= check(r.rows == 1 && r.get(0, 2) == 3 && r.reshape(2, 2).get(1, 1) == 4, "reshape");

        Random rng = new Random(0);
        Matrix gx = Matrix.randn(6, 3, 1.0, rng);
        int[] gy = {0, 1, 2, 1, 0, 2};
        for (String act : new String[]{"sigmoid", "tanh"}) {
            double err = GradientCheck.maxRelativeError(new MLP(3, 5, 3, act, 1), gx, gy, 1e-5);
            ok &= check(err < 1e-6, "gradient check " + act + " (rel err " + String.format("%.2e", err) + ")");
        }
        MLP xor = new MLP(2, 4, 2, "tanh", 0);
        train(xor, xorX(), XOR_Y, new Optimizers.Momentum(0.5, 0.9, false), 300, 4, 0, 0);
        ok &= check(xor.accuracy(xorX(), XOR_Y) == 1.0, "XOR solved");
        for (Optimizers.Optimizer opt : new Optimizers.Optimizer[]{new Optimizers.SGD(0.5),
                new Optimizers.Momentum(0.2, 0.9, false), new Optimizers.Momentum(0.2, 0.9, true)}) {
            MLP m = new MLP(2, 4, 2, "tanh", 0);
            double before = m.loss(xorX(), XOR_Y, m.params);
            double after = train(m, xorX(), XOR_Y, opt, 50, 4, 0, 0);
            ok &= check(after < before, opt.name() + " reduces loss " + String.format("%.4f -> %.4f", before, after));
        }
        System.out.println(ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
        return ok;
    }
}
