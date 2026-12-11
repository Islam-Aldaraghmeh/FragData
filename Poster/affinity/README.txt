Editable Affinity version of the poster
=======================================

1. In Affinity: File > Open...  (not File > Place: Place keeps the PDF as a non-editable block)
   choose  poster_import.pdf
2. In the PDF import dialog:
   - Favour:  Editable text   (not "Accurate")
   - tick     Group lines of text into text frames
   - DPI 300, all pages
3. File > Save As...  ->  poster.afdesign  (or .afpub if you prefer the Publisher persona)

What you get
- every heading, paragraph and number is a text object in Avenir Next (installed on this Mac)
- every box, pill, arrow and the footer band is a vector shape (edit fill / stroke / corners)
- the charts and molecule drawings are vector groups; their labels are text objects too

vector_assets/
  the same charts and diagrams as standalone SVGs (figure.svg, ms2.svg, ms3_*.svg, mol.svg, frag_*.svg ...).
  File > Place any of them if you want a fresh copy of a chart with its own layer structure.

Page size
  847 x 1195 mm = A0 (841 x 1189) + 3 mm bleed on every side, already included.
  Export (File > Export > PDF for print) at this size with NO extra bleed. Keep text >= 13 mm from the page edge.
  File name for submission: Aldaraghmeh_MS3Glacier.pdf
