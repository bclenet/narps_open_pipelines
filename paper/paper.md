---
title: 'NARPS Open Pipelines: A codebase reproducing the 70 pipelines of the NARPS study shared as an open resource for the community'
tags:
  -
authors:
  - name: Boris Clénet
    orcid: 0009-0006-7727-5100
    affiliation: 1
  - name: Élodie Germani
    orcid: 0000-0002-5786-9538
    affiliation: 2
  - name: Jeremy Lefort-Besnard
  - name: NARPS Open Pipelines conributors
  - name: Camille Maumet
    orcid: 0000-0002-6290-553X
    affiliation: 1
affiliations:
 - name: Univ Rennes, Inria, CNRS, Inserm
   index: 1
 - name: Institution Name, Country
   index: 2
date: 27 November 2026
bibliography: paper.bib
---

# Summary

# Statement of need

Background. To answer a research question of
interest, brain practitioners typically craft their own pipeline
with a specific set of configurations based on existing and
highly-configurable neuroimaging software. The choices made by
different experts can lead to non-negligible variability in results,
yet little is known about the size of the analytical space, and no
complete model of it is available.

Objective. Building on the NARPS multi-analyst study, in which
70 expert teams analyzed the same fMRI data to test the same
hypotheses, each with its own pipeline, we propose to build a
realistic variability model of the analytical space. We ask how
reliably and how completely such a model can be mined from
heterogeneous artifacts, and what it reveals about the space
explored by the 70 teams.

fMRI > 

What is analytical variability

NARPS data [@botvinik-nezer_fmri_2019]
NARPS [@botvinik-nezer_variability_2020]

NARPS Open Pipelines relies on the Nipype python library [@gorgolewski_nipype_2011] to be able to access the analysis software tools used by the NARPS teams.
Hence, NARPS Open Pipelines offers a normalized way to descripe 

NARPS Open Pipelines is an open source, python-based application providing running pipelines (workflows) for
some of the pipelines described in the NARPS project.
NARPS Open Pipelines also provides features to access NARPS metadata, to run the pipelines conveniently, and to test the pipeline code.

# State of the field

# Software design

Why code factorisation was limited
Importance of CI in the context of reproductibility ?
Gestion de versions ?

# Research impact statement

[@lebartzlyan2026controlling]

# AI usage disclosure

No generative AI tools were used in the development of this software, the writing
of this manuscript, or the preparation of supporting materials.

# Acknowledgements

This project was supported by Région Bretagne (Boost MIND) and by Inria (Exploratory action GRASP). We acknowledge the work from all contributors listed in [@narps_open_pipelines].

# References
