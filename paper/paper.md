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
  - name: Mathieu Acher
  - name: Élise Bannier
  - name: Arshitha Basavaraj
  - name: Liz Bushby
  - name: Trang Cao
  - name: Isabelle Corouge
  - name: Michael Dayan 
  - name: Rémi Gau
  - name: Malo Gaubert
  - name: Anne-Gaëlle Geffroy
  - name: Yaroslav Halchenko
  - name: Gauthier Le Bartz Lyan
  - name: Anna Menacher
  - name: Youenn Merel Jourdan
  - name: Alexandre Pron
  - name: Melvin Selim Atay
  - name: Paul Taylor
  - name: Michelle Wang
  - name: Aimee Westbrook
  - name: ORIGAMI lab hackathon (September 2023) -  Others ?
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
date: 27 November 2026
bibliography: paper.bib
---

# Summary

# Statement of need

To answer a research question of interest, brain practitioners typically craft their own pipeline with a specific set of configurations based on existing and highly-configurable neuroimaging software. The choices made by different experts can lead to non-negligible variability in results. This phenomenon, known as *analytical variability*, effectively calls for a better understanding of the impact of different analytical pipelines on neuroimaging findings [@kiar_why_2024].

In order to investigate analytical variability in the context of task-based functional MRI (fMRI) analyses, the NARPS project [@botvinik-nezer_variability_2020] was initiated. This landmark paper published in Nature consisted in a multi-analyst study, in which 70 expert teams analyzed the same fMRI dataset [@botvinik-nezer_fmri_2019] to test the same hypotheses, each with its own analysis pipeline. The study highlighted that although assessing the same research questions, the performed analyses could lead to different outcomes. Each of the 70 teams had to describe its pipeline in a questionnaire derived from the COBIDAS best practices [@nichols_best_2017], [@botvinik-nezer_variability_2020]. The teams also reported their result data in the form of NeuroVault [@gorgolewski_neurovaultorg_2015] collections containing output statistic maps. COBIDAS lists a set of items that must be described for complete reporting of an MRI study divided in high-level sections. While COBIDAS enhances the reporting of neuroimaging studies, it is not a formal representation, hence a lot of variability can be observed in the self-reporting of the NARPS teams' pipelines in terms of verbosity, the text might include ambiguity or incorrectness, and values are rarely shared using a common vocabulary.

Overall, the results and output data providing from NARPS are not optimal to study the analytical variability of the NARPS teams' pipelines, and could benefit from more structured, editable and testable material that would allow for pipeline comparison, reproduction, and evaluation.

Based on these observations, the NARPS Open Pipelines project started. It is an open source, python-based application aiming at reproducing the 70 pipelines from NARPS in the form of source code, and as such providing running workflows for all the pipelines described in the NARPS project. NARPS Open Pipelines also provides features to access NARPS metadata, to run the pipelines conveniently, and to test the pipeline code. NARPS Open Pipelines relies on the Nipype python library [@gorgolewski_nipype_2011] to execute the analysis software tools originally used by the NARPS teams. Among them, SPM [], FSL [] and AFNI [] are the most frequently used []. Appart from being a common workflow manager in neuroimaging, and providing python interfaces to most of the software tools in the field, Nipype offers a normalized and uniform way to write pipelines, which is beneficial for NARPS Open Pipelines.

> why it is useful
  * compare pipelines between each other/ Because workflows are graphs, we aim at identifying common branches, nodes or paths, and how they impact variability
  * a uniform way to declare variables and methods (vs COBIDAS which has inherent variability) > easier to 
  * easier to parametrize / tweak pipelines and uniform way to rerun them

# State of the field

Research about analytical variability
research about narps ?
Other collections of pipelines ?

# Software design

Process of pipeline writing
* read the COBIDAS description 
* use a predefined template for pipeline (i.e.: must be inherit from the Pipeline class)
* implement unit testing and pipeline testing

Test suite
* unit testing > Github Actions
* pipeline testing: Because running pipelines takes computation time and resources. 108 subjects, with each 4 runs of 4D fMRI data (~GB of data per subject)
  * Not possible on Github Actions
  * strategy with 20, 40, 60, 80 subjects

For the same reasons, and to limit the impact on reproducibility
we limited code factorisation to features that have fewer chances to change over time (accces to original data and metadata, some abstract classes).


Docker image building > limits the variability caused by software dependencies / improves reproductibility
Importance of CI in the context of reproducibility ?
Gestion de versions ? > 
Project management > because 70 pipelines is a lot 
Hackathons

# Research impact statement

NARPS Open Pipelines serves as the input codebase for the experimentations conducted by [@lebartzlyan2026controlling]. In this article, Le Bartz-Lyan and colleagues ...

# AI usage disclosure

No generative AI tools were used in the development of this software, the writing
of this manuscript, or the preparation of supporting materials.

# Acknowledgements

This project was supported by Région Bretagne (Boost MIND) and by Inria (Exploratory action GRASP). We acknowledge the work from all contributors listed in [@narps_open_pipelines].

# References
