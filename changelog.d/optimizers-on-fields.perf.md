The L-BFGS and the trust region keep the design and their work vectors on the solver's device, as fields; the
L-BFGS no longer copies them to the host, which made a 48² run a third faster
