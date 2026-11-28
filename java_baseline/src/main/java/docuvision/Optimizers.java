package docuvision;

import java.util.function.Function;

/**
 * Optimisers. step() receives a function p -> (loss, grads) so that Nesterov can
 * evaluate the gradient at its look-ahead point.
 *   SGD      : theta <- theta - lr g(theta)
 *   Momentum : v <- mu v - lr g(theta);        theta <- theta + v
 *   Nesterov : v <- mu v - lr g(theta + mu v); theta <- theta + v
 */
public final class Optimizers {
    private Optimizers() {}

    public interface Optimizer {
        double step(Matrix[] params, Function<Matrix[], MLP.LossGrad> gradFn);
        String name();
    }

    public static final class SGD implements Optimizer {
        final double lr;
        public SGD(double lr) { this.lr = lr; }
        public String name() { return "SGD(lr=" + lr + ")"; }
        public double step(Matrix[] p, Function<Matrix[], MLP.LossGrad> gradFn) {
            MLP.LossGrad r = gradFn.apply(p);
            for (int k = 0; k < p.length; k++) p[k] = p[k].sub(r.grads()[k].scale(lr));
            return r.loss();
        }
    }

    public static final class Momentum implements Optimizer {
        final double lr, mu;
        final boolean nesterov;
        Matrix[] v;
        public Momentum(double lr, double mu, boolean nesterov) { this.lr = lr; this.mu = mu; this.nesterov = nesterov; }
        public String name() { return (nesterov ? "Nesterov" : "Momentum") + "(lr=" + lr + ", mu=" + mu + ")"; }
        public double step(Matrix[] p, Function<Matrix[], MLP.LossGrad> gradFn) {
            if (v == null) {
                v = new Matrix[p.length];
                for (int k = 0; k < p.length; k++) v[k] = new Matrix(p[k].rows, p[k].cols);
            }
            Matrix[] at = p;
            if (nesterov) {
                at = new Matrix[p.length];
                for (int k = 0; k < p.length; k++) at[k] = p[k].add(v[k].scale(mu));  // look-ahead
            }
            MLP.LossGrad r = gradFn.apply(at);
            for (int k = 0; k < p.length; k++) {
                v[k] = v[k].scale(mu).sub(r.grads()[k].scale(lr));
                p[k] = p[k].add(v[k]);
            }
            return r.loss();
        }
    }
}
