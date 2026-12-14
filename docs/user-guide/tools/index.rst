.. _command_line_tools:

******************
Command-line Tools
******************

You can get a list of all available command-line tools by typing

.. code-block:: sh

  ctapipe-info --tools


Data Processing Tools
=====================

* `ctapipe-quickstart <ctapipe.tools.quickstart.QuickStartTool>`: create some default analysis configurations and a working directory
* `ctapipe-process <ctapipe.tools.process.ProcessorTool>`: Process event data in any supported format from R0/R1/DL0 to DL1 or DL2 HDF5 files.
* `ctapipe-apply-models <ctapipe.tools.apply_models.ApplyModels>`: Tool to apply machine learning models in bulk (as opposed to event by event).
* `ctapipe-calculate-pixel-statistics <ctapipe.tools.calculate_pixel_stats.PixelStatisticsCalculatorTool>`: Tool to aggregate statistics
  and detect outliers from pixel-wise image data.
* `ctapipe-train-disp-reconstructor <ctapipe.tools.train_disp_reconstructor.TrainDispReconstructor>` :
  Train the ML models for the  `~ctapipe.reco.DispReconstructor` (monoscopic reconstruction)
* `ctapipe-train-energy-regressor <ctapipe.tools.train_energy_regressor.TrainEnergyRegressor>`:
  Train the ML models for the `~ctapipe.reco.EnergyRegressor` (energy estimation)
* `ctapipe-train-particle-classifier <ctapipe.tools.train_particle_classifier.TrainParticleClassifier>`:
  Train the ML models for the  `~ctapipe.reco.ParticleClassifier` (gamma-hadron separation)
* `ctapipe-optimize-event-selection <ctapipe.tools.optimize_event_selection.EventSelectionOptimizer>`:
  Calculate gamma/hadron and direction cuts (e.g. for IRF calculation).
* `ctapipe-compute-irf <ctapipe.tools.compute_irf.IrfTool>`: Calculate an IRF with or without applying a direction cut
  and optionally benchmarks.
* `ctapipe-store-astropy-cache <ctapipe.tools.store_astropy_cache.main>`: Store astropy downloadable data
  in a given directory. Useful to run ctapipe in clusters where worker nodes might not have internet access.

File Management Tools:
======================
* `ctapipe-merge <ctapipe.tools.merge.MergeTool>`:   Merge multiple ctapipe HDF5 files into one
* ``ctapipe-fileinfo``:  Display product metadata from ctapipe HDF5 and FITS output files,
  including optimized cuts, IRFs, and IRF benchmarks.

Other Tools
===========

* ``ctapipe-info``:  print information about your ctapipe installation and its command-line tools.
* `ctapipe-dump-instrument <ctapipe.tools.dump_instrument.DumpInstrumentTool>`:
  writes instrument information from any supported event input file as FITS,
  ECSV, HDF5, or CTAO service data. Service-data products include validated CTAO
  contact, curation, and provenance metadata.
* `ctapipe-display-dl1 <ctapipe.tools.display_dl1.DisplayDL1Calib>`: Displays camera images.

Examples
========
The following pages contain examples on how to use the command-line tools.

.. toctree::
  :maxdepth: 1

  dl2_guide
  irf_guide
