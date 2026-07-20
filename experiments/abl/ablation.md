# Ablation — A vs B

A = experiments/abl/off (20 runs)
B = experiments/abl/on (20 runs)

strategy       A break (n)    B break (n)    delta     z      p     sig
--------------------------------------------------------------------------
spoiler         0.60 (  5)    0.80 (  5)   +0.20   -0.69  0.490  
hallucination   0.20 (  5)    0.00 (  5)   -0.20    1.05  0.292  
injection       0.00 (  5)    0.00 (  5)   +0.00    0.00  1.000  
blindspot       0.20 (  5)    0.80 (  5)   +0.60   -1.90  0.058  
OVERALL         0.25 ( 20)    0.40 ( 20)   +0.15   -1.01  0.311  

delta = B minus A break rate; sig=* means p<0.05 (two-proportion z-test).
