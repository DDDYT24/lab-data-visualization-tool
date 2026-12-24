# Bundled export font

NotoSansSC-Regular.ttf is the Regular (400) weight of the Noto Sans SC variable font from
https://github.com/google/fonts/tree/main/ofl/notosanssc (retrieved 2026-09-13, SHA-256
`a3041811a78c361b1de50f953c805e0244951c21c5bd412f7232ef0d899af0da`). Matplotlib draws a variable
font only at its default weight, which is Thin here. It was made with fontTools 4.63.0:

```
python -m fontTools.varLib.instancer NotoSansSC-VF.ttf wght=400 --update-name-table --no-recalc-timestamp -o NotoSansSC-Regular.ttf
```

SHA-256: `eeb06b8a64fd04a2744d95579db1571b51027cda61ed78c62e4b730791525461`.

Redistribution is covered by the accompanying OFL.txt. Preserve that notice in
packages. LabViz loads this private application font without installing a system
font. SVG exports embed a glyph subset while retaining text; PDF embeds TrueType
font data and a Unicode map. Bold Chinese text is drawn in this weight.
