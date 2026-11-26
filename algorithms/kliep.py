# KLIEP algorithm for sequential change point detection from the papers 
# “Direct importance estimation for covariate shift adaptation” (Annals of the Institute of Statistical Mathematics, 2008)
# by M. Sugiyama, T. Suzuki, S. Nakajima, H. Kashima, P. von Bunau, and M. Kawanabe
# and
# "Change-point detection in time-series data by relative density-ratio estimation" (Neural Networks, 2013)
# by S. Liu, M. Yamada, N. Collier, and M. Sugiyama

import numpy as np
from numbers import Integral
import cvxpy as cvx
from sklearn.metrics.pairwise import pairwise_distances


class KLIEP:
    def __init__(self, window_size=10, sigma=0.1, threshold=np.inf,
                 n_centers=None, center_seed=0):
        if n_centers is not None and (
            isinstance(n_centers, bool) or not isinstance(n_centers, Integral)
            or not 1 <= n_centers <= window_size
        ):
            raise ValueError('n_centers must be None or an integer in [1, window_size]')
        if isinstance(center_seed, bool) or not isinstance(center_seed, Integral) or center_seed < 0:
            raise ValueError('center_seed must be a nonnegative integer')
        self.window_size = window_size
        self.sigma = sigma
        self.threshold = threshold
        # None keeps all test-window observations as centers (original KLIEP).
        self.n_centers = n_centers
        self.center_seed = center_seed
        self._center_rng = np.random.default_rng(center_seed)

    def compute_test_stat(self, X):
        # Restart center sampling for each sequence, independently of data RNGs.
        self._center_rng = np.random.default_rng(self.center_seed)
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        # More convenient notation
        b = self.window_size
        
        # Sample size
        n = X.shape[0]
        
        # Initialization
        T = np.zeros(n)
        stopping_time = -1
        
        for t in range(2*b + 1, n):
            
            # Test sample
            X_te = X[t-b:t]
            # Reference sample
            X_re = X[t-2*b:t-b]
            T[t] = self._kliep(X_te, X_re, self.sigma)
            
            if T[t] > self.threshold:
                stopping_time = t
                break
        
        # Array of test statistics
        if stopping_time != -1:
            T = T[:stopping_time + 1]
        
        return T, stopping_time
    
    def _kliep(self, X_te, X_re, sigma):
        # Test sample size
        n_te = X_te.shape[0]
        # Reference sample size
        n_re = X_re.shape[0]
        
        # Compute pairwise distances
        n_centers = n_te if self.n_centers is None else self.n_centers
        if n_centers > n_te:
            raise ValueError('n_centers exceeds the actual test-window size')
        if n_centers == n_te:
            # Preserve the original distance computation, including its diagonal.
            centers = X_te
            te_te_dist = pairwise_distances(X_te)
        else:
            # Uniform sampling without replacement; using a permutation also
            # makes different center counts nested at the same sampling step.
            indices = np.sort(self._center_rng.permutation(n_te)[:n_centers])
            centers = X_te[indices]
            te_te_dist = pairwise_distances(X_te, centers)
        re_te_dist = pairwise_distances(X_re, centers)
        
        # Compute kernel matrices
        te_te_kernel = np.exp(-0.5 * (te_te_dist / sigma)**2)
        re_te_kernel = np.exp(-0.5 * (re_te_dist / sigma)**2)
        
        # Initialize a vector of coefficients
        theta = cvx.Variable(n_centers)
        
        # Objective
        obj = cvx.Maximize(cvx.sum(cvx.log(te_te_kernel @ theta)))
        
        # Constraints
        constraints = [cvx.sum(re_te_kernel @ theta) == n_re, theta >= 0]
        
        # Problem
        prob = cvx.Problem(obj, constraints)
        prob.solve(solver='SCS', eps=1e-2)
        
        return obj.value
    
    
