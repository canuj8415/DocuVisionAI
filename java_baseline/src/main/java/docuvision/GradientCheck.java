package docuvision;

/** Central-difference gradient check: dL/dtheta_i ~ (L(theta+eps e_i) - L(theta-eps e_i)) / (2 eps). */
public final class GradientCheck {
    private GradientCheck() {}

    /** Returns the maximum (over parameter tensors) relative error ||a-n|| / (||a|| + ||n||). */
    public static double maxRelativeError(MLP model, Matrix x, int[] y, double eps) {
        Matrix[] p = model.params;
        Matrix[] analytic = model.lossAndGrads(x, y, p).grads();
        double worst = 0;
        for (int k = 0; k < p.length; k++) {
            Matrix num = new Matrix(p[k].rows, p[k].cols);
            for (int i = 0; i < p[k].data.length; i++) {
                double old = p[k].data[i];
                p[k].data[i] = old + eps;
                double lp = model.loss(x, y, p);
                p[k].data[i] = old - eps;
                double lm = model.loss(x, y, p);
                p[k].data[i] = old;
                num.data[i] = (lp - lm) / (2 * eps);
            }
            double rel = analytic[k].sub(num).norm() / Math.max(analytic[k].norm() + num.norm(), 1e-12);
            worst = Math.max(worst, rel);
        }
        return worst;
    }
}
