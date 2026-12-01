# Build the reproduction report

Run these commands from this directory. The checked-in PDF figures are sufficient to compile the document.

```sh
tectonic supermimic-reproduction.tex
```

To regenerate the vector figures from the archived evaluation records before compiling, install Matplotlib and NumPy and run:

```sh
python figures.py
tectonic supermimic-reproduction.tex
```

The report also uses the repository's overlay preview PNG. The full overlay video is linked in the PDF.
