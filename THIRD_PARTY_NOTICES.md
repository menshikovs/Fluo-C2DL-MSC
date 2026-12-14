# Third-party notices

The MIT license in [LICENSE](LICENSE) applies to the project's own source code and documentation. The material listed here keeps its own license. All licenses listed are permissive or are used only as separately installed libraries, and are compatible with distributing the project code under MIT.

## Adapted source code (included in this repository)

### soft-clDice
`training/losses.py` contains soft skeletonisation and soft-clDice functions that follow the official implementation at https://github.com/jocpae/clDice (Shit et al., CVPR 2021). The released models did not use the clDice term (its weight is zero).

MIT License

Copyright (c) 2021 Johannes C. Paetzold and Suprosanna Shit

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Dependencies (installed by the user, not redistributed here)

| Package | Version | Source | License | Copyright |
|---|---|---|---|---|
| PyTorch | 2.8.0 | pytorch.org | BSD-3-Clause | Copyright (c) 2016- Facebook, Inc (Adam Paszke) and others |
| NumPy | 2.5.5 | numpy.org | BSD-3-Clause and others | Copyright (c) 2005-2025, NumPy Developers |
| SciPy | 1.18.1 | scipy.org | BSD-3-Clause | Copyright (c) 2001-2002 Enthought, Inc., 2003- SciPy Developers |
| scikit-image | 0.26.0 | scikit-image.org | BSD-3-Clause (some files under other permissive licenses) | Copyright 2009-2022 the scikit-image team |
| opencv-python-headless | 5.1.0.95 | github.com/opencv/opencv-python | Apache-2.0 (OpenCV); packaging MIT | OpenCV team; packaging Copyright (c) Olli-Pekka Heinisuo |
| tifffile | 2026.11.26 | github.com/cgohlke/tifffile | BSD-3-Clause | Copyright (c) 2008-2026, Christoph Gohlke |
| imagecodecs | 2026.11.11 | github.com/cgohlke/imagecodecs | BSD-3-Clause; bundles codec libraries with their own licenses | Copyright (c) 2008-2026, Christoph Gohlke |
| psutil (training) | 7.2.2 | github.com/giampaolo/psutil | BSD-3-Clause | Copyright (c) 2009, Jay Loden, Dave Daeschler, Giampaolo Rodola |
| pandas (training) | 3.1.2 | pandas.pydata.org | BSD-3-Clause | Copyright (c) 2008-2011, AQR Capital Management, Lambda Foundry, PyData Development Team and contributors |
| pytest (tests) | 9.2.0 | pytest.org | MIT | Copyright (c) 2004 Holger Krekel and others |
| matplotlib (optional) | 3.11.2 | matplotlib.org | Matplotlib license (PSF-based) | Matplotlib Development Team |
| Pillow (via scikit-image; figures) | 13.0.0 | python-pillow.org | MIT-CMU | Secret Labs AB, Fredrik Lundh, Jeffrey A. Clark and contributors |

Binary wheels may bundle further libraries (for example CUDA components in PyTorch, FFmpeg under the LGPL in OpenCV wheels) under their own terms.

## Not included
The Cell Tracking Challenge evaluation tools and datasets are not redistributed. No pretrained third-party weights are used.

## Provenance
No other adapted third-party source was identified by searching the included files; provenance otherwise rests on the project's own history.
