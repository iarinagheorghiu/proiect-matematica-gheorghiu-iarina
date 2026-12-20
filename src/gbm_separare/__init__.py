"""Separarea radionecrozei de recidiva glioblastomului in RMN multiparametric.

Module:
    algebra  - SVD trunchiat, pseudoinversa, operatori proximali
    rpca     - Robust PCA prin IALM
    tensor   - desfasurari, produse n-mod, HOSVD
    nmf      - factorizare nenegativa (Lee-Seung)
    phantom  - fantoma sintetica post-tratament cu componente cunoscute
    metrics  - erori relative, AUC, separabilitate
    pipeline - partitionarea modurilor SVD, demixarea NMF si prin pseudoinversa
"""
