# EnclosedVoids

This repository contains the code to reproduce some results of the paper: 

    " Eliminating enclosed voids in topology optimization using a linear PDE-constrained framework"

## How to use

Just clone the repository and instantiate the Julia environment provided with:
```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```
and then run the `reproduce` function in the `EnclosedVoids` module. For example, to reproduce the results of Figure 4, you can run:
```julia
using EnclosedVoids
reproduce()
```
Providing arguments to the reproduce function allows to change the domain case, the mesh size, the order of the finite elements, and other parameters. See the docstring of the `reproduce` function for more details.
