# Spatial RSSM v1 — diagnostic record

6000 updates; final checkpoint selected using validation loss only. See training_summary.json and validation_diagnosis.json. Fixed middle windows show image stretching despite better PSNR. This motivates v2 smoothness/fold regularization using validation evidence only. The known_test_diagnostic.json uses previously observed logs and is not a new blind test; it is not used to select v2. Weights remain under runs/ locally and on the server. Geometry is DGGT pseudo-label geometry, actions are motion-derived conditions.
