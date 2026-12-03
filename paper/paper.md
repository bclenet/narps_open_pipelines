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
    affiliation: 3
  - name: NARPS Open Pipelines Conributors
    affiliation: 4
  - name: Camille Maumet
    orcid: 0000-0002-6290-553X
    affiliation: 1
affiliations:
  - name: Univ Rennes, Inria, CNRS, Inserm
    index: 1
  - name: LTSI, France
    index: 2
  - name: Independent Researcher, France
    index: 3
  - name: Null
    index: 4
date: 27 November 2026
bibliography: paper.bib
---

# Summary

# Statement of need

To answer a research question of interest, brain practitioners typically craft their own pipeline with a specific set of configurations based on existing and highly-configurable neuroimaging software. The choices made by different experts can lead to non-negligible variability in results. This phenomenon, known as *analytical variability*, effectively calls for a better understanding of the impact of different analytical pipelines on neuroimaging findings [@kiar_why_2024].

In order to investigate this analytical variability in the context of task-based functional MRI (fMRI) analyses, the NARPS project [@botvinik-nezer_variability_2020] was initiated. This landmark paper published in Nature consisted in a multi-analyst study, in which 70 expert teams analyzed the same fMRI dataset [@botvinik-nezer_fmri_2019] to test the same hypotheses, each with its own analysis pipeline. The study highlighted that although assessing the same research questions, the performed analyses could lead to different outcomes. Each of the 70 teams had to describe its pipeline in a questionnaire derived from the COBIDAS best practices [@nichols_best_2017], [@botvinik-nezer_variability_2020]. In short, COBIDAS lists a set of items that must be described for complete reporting of an MRI study divided in high-level sections. The teams also reported their result data in the form of NeuroVault [@gorgolewski_neurovaultorg_2015] collections containing output statistic maps. While COBIDAS enhances the reporting of neuroimaging studies, it is not a formal representation, hence a lot of variability can be observed in the self-reporting of the NARPS teams' pipelines in terms of verbosity, the text might include ambiguity or incorrectness, and values are rarely shared using a common vocabulary.

> not sufficient to analyse variability

Based on these observations, the NARPS Open Pipelines project started. It is an open source, python-based application providing running workflows for the pipelines described in the NARPS project. NARPS Open Pipelines also provides features to access NARPS metadata, to run the pipelines conveniently, and to test the pipeline code. NARPS Open Pipelines relies on the Nipype python library [@gorgolewski_nipype_2011] to execute the analysis software tools used by the NARPS teams. Appart being a common workflow manager in neuroimaging, and offering python interfaces to most of the software tools in the field, Nipype offers a normalized and uniform way to write pipelines, which is beneficial for NARPS Open Pipelines.

> why it is useful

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
