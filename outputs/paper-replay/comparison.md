| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | T(A,hit,B) | counts | 0.666667 | 0.666667 | 0.0e+00 | exact match |
| Model-based | R(A,hit,B) | counts | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | T(A,hit,END) | counts | 0.333333 | 0.333333 | 0.0e+00 | exact match |
| Model-based | R(A,hit,END) | counts | -1.000000 | -1.000000 | 0.0e+00 | exact match |
| Model-based | T(B,stick,END) | counts | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| Model-based | R(B,stick,END) | counts | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | T(C,hit,D) | counts | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| Model-based | R(C,hit,D) | counts | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | T(D,hit,E) | counts | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| Model-based | R(D,hit,E) | counts | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | T(E,stick,END) | counts | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| Model-based | R(E,stick,END) | counts | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(A) | sweep 1 | -0.333333 | -0.333333 | 0.0e+00 | exact match |
| Model-based | V(B) | sweep 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(C) | sweep 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(D) | sweep 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(E) | sweep 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(A) | sweep 2 | -0.333333 | -0.333333 | 0.0e+00 | exact match |
| Model-based | V(B) | sweep 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(C) | sweep 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(D) | sweep 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(E) | sweep 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | G(A) | game 1 step 1 | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| Monte Carlo | G(B) | game 1 step 2 | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| Monte Carlo | G(A) | game 2 step 1 | -1.000000 | -1.000000 | 0.0e+00 | exact match |
| Monte Carlo | G(C) | game 3 step 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | G(D) | game 3 step 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | G(E) | game 3 step 3 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | G(A) | game 4 step 1 | -1.000000 | -1.000000 | 0.0e+00 | exact match |
| Monte Carlo | G(B) | game 4 step 2 | -1.000000 | -1.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(A) | average | -0.333333 | -0.333333 | 0.0e+00 | exact match |
| Monte Carlo | N(A) | sample count | 3.000000 | 3.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(B) | average | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | N(B) | sample count | 2.000000 | 2.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(C) | average | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | N(C) | sample count | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(D) | average | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | N(D) | sample count | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(E) | average | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | N(E) | sample count | 1.000000 | 1.000000 | 0.0e+00 | exact match |
| TD(0) | V(A) | pass 1, game 1 step 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(B) | pass 1, game 1 step 2 | 0.100000 | 0.100000 | 0.0e+00 | exact match |
| TD(0) | V(A) | pass 1, game 2 step 1 | -0.100000 | -0.100000 | 0.0e+00 | exact match |
| TD(0) | V(C) | pass 1, game 3 step 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(D) | pass 1, game 3 step 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(E) | pass 1, game 3 step 3 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(A) | pass 1, game 4 step 1 | -0.080000 | -0.080000 | 0.0e+00 | exact match |
| TD(0) | V(B) | pass 1, game 4 step 2 | -0.010000 | -0.010000 | -8.7e-18 | match (floating-point rounding only) |
| TD(0) | V(A) | pass 2, game 1 step 1 | -0.073000 | -0.073000 | -1.4e-17 | match (floating-point rounding only) |
| TD(0) | V(B) | pass 2, game 1 step 2 | 0.091000 | 0.091000 | 0.0e+00 | exact match |
| TD(0) | V(A) | pass 2, game 2 step 1 | -0.165700 | -0.165700 | -2.8e-17 | match (floating-point rounding only) |
| TD(0) | V(C) | pass 2, game 3 step 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(D) | pass 2, game 3 step 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(E) | pass 2, game 3 step 3 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(A) | pass 2, game 4 step 1 | -0.140030 | -0.140030 | -2.8e-17 | match (floating-point rounding only) |
| TD(0) | V(B) | pass 2, game 4 step 2 | -0.018100 | -0.018100 | -3.5e-18 | match (floating-point rounding only) |
| TD(0) | V(A) | final | -0.140030 | -0.140030 | -2.8e-17 | match (floating-point rounding only) |
| TD(0) | V(B) | final | -0.018100 | -0.018100 | -3.5e-18 | match (floating-point rounding only) |
| TD(0) | V(C) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(D) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(E) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(A,hit) | pass 1, game 1 step 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(B,stick) | pass 1, game 1 step 2 | 0.100000 | 0.100000 | 0.0e+00 | exact match |
| Q-learning | Q(A,hit) | pass 1, game 2 step 1 | -0.100000 | -0.100000 | 0.0e+00 | exact match |
| Q-learning | Q(C,hit) | pass 1, game 3 step 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(D,hit) | pass 1, game 3 step 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(E,stick) | pass 1, game 3 step 3 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(A,hit) | pass 1, game 4 step 1 | -0.080000 | -0.080000 | 0.0e+00 | exact match |
| Q-learning | Q(B,stick) | pass 1, game 4 step 2 | -0.010000 | -0.010000 | -8.7e-18 | match (floating-point rounding only) |
| Q-learning | Q(A,hit) | pass 2, game 1 step 1 | -0.072000 | -0.072000 | -1.4e-17 | match (floating-point rounding only) |
| Q-learning | Q(B,stick) | pass 2, game 1 step 2 | 0.091000 | 0.091000 | 0.0e+00 | exact match |
| Q-learning | Q(A,hit) | pass 2, game 2 step 1 | -0.164800 | -0.164800 | 0.0e+00 | exact match |
| Q-learning | Q(C,hit) | pass 2, game 3 step 1 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(D,hit) | pass 2, game 3 step 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(E,stick) | pass 2, game 3 step 3 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(A,hit) | pass 2, game 4 step 1 | -0.139220 | -0.139220 | 0.0e+00 | exact match |
| Q-learning | Q(B,stick) | pass 2, game 4 step 2 | -0.018100 | -0.018100 | -3.5e-18 | match (floating-point rounding only) |
| Q-learning | Q(A,stick) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(A,hit) | final | -0.139220 | -0.139220 | 0.0e+00 | exact match |
| Q-learning | Q(B,stick) | final | -0.018100 | -0.018100 | -3.5e-18 | match (floating-point rounding only) |
| Q-learning | Q(B,hit) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(C,stick) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(C,hit) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(D,stick) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(D,hit) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(E,stick) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(E,hit) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
