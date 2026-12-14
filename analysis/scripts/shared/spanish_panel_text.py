#!/usr/bin/env python3
"""Translate live Matplotlib text into Spanish without touching plotted data.

Each renderer builds its figure once in English, saves the English master and
the English panel crops, then calls `translate_figure` on the same live figure
and saves the Spanish master from it. Only `Text` artists are rewritten, so no
axis limit, tick position, colour or data point can move between the two
languages. The isolated panels under `panels/` are English-only by design; the
Spanish output exists at the whole-figure level only.

Replacements run longest-first so that "Body weight gain" is consumed before
"Body weight", and Spanish already written is never translated again, so that
"median" cannot fire inside the "Distancia mediana" of a longer entry. A
trailing pass fixes the decimal comma used in Spanish scientific writing for
the numbers that appear inside annotations.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator
from matplotlib.text import Text


GENERIC: dict[str, str] = {
    "Urine glucose": "Glucosa urinaria",
    "Cholesterol": "Colesterol",
    "Tissue distant\nfrom SMA": "Tejido alejado\nde SMA",
    # --- experimental vocabulary -----------------------------------------
    "Control": "Control",
    "Diabetic": "Diabético",
    "Diabetic (merged)": "Diabético (agrupado)",
    "STZ": "STZ",
    "Female": "Hembra",
    "Male": "Macho",
    "Females": "Hembras",
    "Males": "Machos",
    "Both sexes": "Ambos sexos",
    "Sex": "Sexo",
    "Treatment": "Tratamiento",
    "Therapy": "Terapia",
    "animals": "animales",
    "animal": "animal",
    "mice": "ratones",
    "mouse": "ratón",
    "cages": "jaulas",
    "cage": "jaula",
    "eyes": "ojos",
    "eye": "ojo",
    "Right eye": "Ojo derecho",
    "Left eye": "Ojo izquierdo",
    # --- Figure 1, body weight -------------------------------------------
    "Body-weight trajectory": "Trayectoria de peso corporal",
    "Total body-weight gain": "Ganancia total de peso corporal",
    "Body-weight gain": "Ganancia de peso corporal",
    "Growth rate": "Tasa de crecimiento",
    "Body weight (g)": "Peso corporal (g)",
    "Body weight": "Peso corporal",
    "Weight gain (g)": "Ganancia de peso (g)",
    "Growth rate (g/day)": "Tasa de crecimiento (g/día)",
    "Age (days)": "Edad (días)",
    "Postnatal age (days)": "Edad postnatal (días)",
    "Weeks on study": "Semanas en estudio",
    "Week": "Semana",
    "weekly bins, mean ± SD": "intervalos semanales, media ± DE",
    "Mass and hyperglycaemia are uncoupled": "Masa e hiperglicemia están desacopladas",
    "thin: animals": "fino: animales",
    "band: mean ± SD": "banda: media ± DE",
    "7-day bins": "intervalos de 7 días",
    "thin:": "fino:",
    "band:": "banda:",
    "bars:": "barras:",
    "dots:": "puntos:",
    # --- Figure 2, glycaemia ---------------------------------------------
    "Fasting glycaemia": "Glicemia en ayuno",
    "Peak fasting glucose (mg/dL)": "Glucosa máxima en ayuno (mg/dL)",
    "Peak fasting glycaemia": "Glicemia máxima en ayuno",
    "Fasting glucose (mg/dL)": "Glucosa en ayuno (mg/dL)",
    "Blood glucose (mg/dL)": "Glucosa sanguínea (mg/dL)",
    "Glucose (mg/dL)": "Glucosa (mg/dL)",
    "Glucose excursion": "Excursión de glucosa",
    "Diabetic threshold": "Umbral diabético",
    "Glucose criterion": "Criterio de glicemia",
    "Above glucose criterion": "Sobre el criterio de glicemia",
    "Below glucose criterion": "Bajo el criterio de glicemia",
    "Induction success": "Éxito de inducción",
    "Failed induction": "Inducción fallida",
    "Confirmed diabetic": "Diabético confirmado",
    "Not confirmed": "No confirmado",
    # The IPGTT axis sits in the right-hand column, where the full phrase
    # runs off the page; in that panel "la carga" can only be the glucose.
    "Time after glucose load (min)": "Tiempo tras la carga (min)",
    "Time (min)": "Tiempo (min)",
    "Total AUC": "ABC total",
    "Incremental AUC": "ABC incremental",
    "AUC (mg/dL x min)": "ABC (mg/dL x min)",
    "AUCi (mg/dL x min)": "ABCi (mg/dL x min)",
    "Assessment round": "Ronda de evaluación",
    "IPGTT": "PTGIP",
    # --- Figure 3, intake -------------------------------------------------
    "Food intake": "Ingesta de alimento",
    "Water intake": "Ingesta de agua",
    "Food intake (g/mouse/day)": "Ingesta de alimento (g/ratón/día)",
    "Water intake (mL/mouse/day)": "Ingesta de agua (mL/ratón/día)",
    "Intake day": "Día de ingesta",
    "High-fat diet window": "Ventana de dieta alta en grasa",
    "High-fat diet": "Dieta alta en grasa",
    "Baseline window": "Ventana basal",
    "Polydipsia": "Polidipsia",
    "Polyphagia": "Polifagia",
    "cage-level datum": "dato a nivel de jaula",
    # --- Figure 1, microscopy --------------------------------------------
    "Retinal wholemount": "Montaje plano de retina",
    "Wholemount": "Montaje plano",
    "Arteriolar area fraction": "Fracción de área arteriolar",
    "Vessel area fraction": "Fracción de área vascular",
    "Vessel length density": "Densidad de longitud vascular",
    "Branch-point density": "Densidad de puntos de ramificación",
    "Vessel calibre": "Calibre vascular",
    "Astrocyte area fraction": "Fracción de área astrocitaria",
    "Astrocyte-vessel apposition": "Aposición astrocito-vaso",
    "Avascular fraction": "Fracción avascular",
    "Area fraction": "Fracción de área",
    "Length density (mm/mm²)": "Densidad de longitud (mm/mm²)",
    "Branch points (/mm²)": "Puntos de ramificación (/mm²)",
    "Calibre (µm)": "Calibre (µm)",
    "Apposition index": "Índice de aposición",
    "Fraction of tissue": "Fracción de tejido",
    "SMA": "SMA",
    "GFAP": "GFAP",
    "Scale bar": "Barra de escala",
    # --- Figure 1, panel titles and keys ----------------------------------
    "Body mass, weekly bins": "Masa corporal, intervalos semanales",
    "Induction criterion per animal": "Criterio de inducción por animal",
    "Animals, ordered within group": "Animales, ordenados dentro del grupo",
    "Off-criterion": "Fuera de criterio",
    "Fisher exact": "Fisher exacta",
    "by round": "por ronda",
    "common": "ventana común",
    "Assessment round": "Ronda de evaluación",
    "IPGTT total AUC": "ABC total del PTGIP",
    "IPGTT blood glucose": "Glucosa sanguínea en PTGIP",
    # --- Figure 2, paired contralateral design ----------------------------
    "Treated eye": "Ojo tratado",
    "Vehicle eye": "Ojo con vehículo",
    "Shared-threshold masks": "Máscaras a umbral compartido",
    "Cellpose nuclei": "Núcleos por Cellpose",
    "Nuclear density": "Densidad nuclear",
    "Mean nuclear area": "Área nuclear media",
    "Nuclear area": "Área nuclear",
    "Nuclei / mm²": "Núcleos / mm²",
    "Retinal thickness": "Grosor retiniano",
    "Thickness": "Grosor",
    "GFAP, glial reactivity": "GFAP, reactividad glial",
    "GLUT8 transporter": "Transportador GLUT8",
    "GLUT8 inside GFAP": "GLUT8 dentro de GFAP",
    "Fraction of GLUT8": "Fracción de GLUT8",
    "DAPI, internal control": "DAPI, control interno",
    "assumption check": "verificación del supuesto",
    "DAPI mean (a.u.)": "DAPI medio (u.a.)",
    "Vehicle\n(left eye)": "Vehículo\n(ojo izquierdo)",
    "Treated\n(right eye)": "Tratado\n(ojo derecho)",
    "top treated · bottom vehicle · same animal": "arriba tratado · abajo vehículo · mismo animal",
    "top treated  ·  bottom vehicle  ·  same animal": "arriba tratado · abajo vehículo · mismo animal",
    "top treated · bottom vehicle": "arriba tratado · abajo vehículo",
    "counts are gain-independent": "los recuentos no dependen de la ganancia",
    "outside the Tukey fences · flagged, retained": "fuera de las cercas de Tukey · señalado, conservado",
    "exact signed-rank floor at 6 pairs": "suelo exacto de rangos con signo con 6 pares",
    "this design could reach significance": "este diseño podía alcanzar significación",
    "animals)": "animales)",
    "animal)": "animal)",
    "mm field": "mm de campo",
    # --- Figure 3, wholemount ---------------------------------------------
    "Segmentation of panel A": "Segmentación del panel A",
    "same field as A": "mismo campo que A",
    "binarised at the": "binarizado en el percentil",
    "in-field percentile": "del campo",
    "SMA network length": "Longitud de la red de SMA",
    "Network clumping": "Agrupamiento de la red",
    "Tissue > 50 µm from SMA": "Tejido a más de 50 µm de SMA",
    "Length density": "Densidad de longitud",
    "Lacunarity": "Lacunaridad",
    "Fraction of tissue": "Fracción de tejido",
    "left eye": "ojo izquierdo",
    "right eye": "ojo derecho",
    # --- Supplementary Figure 1, analytes ---------------------------------
    "Animals per analyte and cell": "Animales por analito y celda",
    "no within-sex test": "sin prueba dentro de sexo",
    "smallest cell": "celda menor",
    "Total cholesterol": "Colesterol total",
    "LDL cholesterol": "Colesterol LDL",
    "HDL cholesterol": "Colesterol HDL",
    "Triglycerides": "Triglicéridos",
    "Glycosuria": "Glucosuria",
    "Control vs STZ": "Control vs STZ",
    # --- Supplementary ----------------------------------------------------
    "Total cholesterol (mg/dL)": "Colesterol total (mg/dL)",
    "Triglycerides (mg/dL)": "Triglicéridos (mg/dL)",
    "Glycosuria (mg/dL)": "Glucosuria (mg/dL)",
    "Lipid profile": "Perfil lipídico",
    "Cohort": "Cohorte",
    "Detectable effect size": "Tamaño de efecto detectable",
    "Power": "Potencia",
    # --- Figure 1, the stage grouping -------------------------------------
    "Body mass by age": "Masa corporal por edad",
    "Total body-weight gain": "Ganancia total de peso corporal",
    "Weight gain per day of follow-up": "Ganancia de peso por día de seguimiento",
    "Weight gain (g/day)": "Ganancia de peso (g/día)",
    "Age at termination": "Edad al sacrificio",
    "Animals, ordered within stage": "Animales, ordenados dentro de la etapa",
    "Intake by stage, cage level": "Ingesta por etapa, nivel de jaula",
    "Fold of control cages": "Múltiplo de las jaulas control",
    "Control vs DM2, Holm": "Control vs DM2, Holm",
    "Control vs STZ, cage level": "Control vs STZ, nivel de jaula",
    "Control vs DM2": "Control vs DM2",
    "Food": "Alimento",
    "Water": "Agua",
    "1 cage": "1 jaula",
    "STZ animals": "Animales STZ",
    "cages)": "jaulas)",
    "Animals": "Animales",
    # --- Figure 2, the laminar analysis -----------------------------------
    "Layers on DAPI": "Capas sobre DAPI",
    "Mean depth profile": "Perfil medio de profundidad",
    "Normalised depth": "Profundidad normalizada",
    "Signal, fraction of peak": "Señal, fracción del máximo",
    "each scaled to its own peak": "cada uno escalado a su propio máximo",
    "Layer coverage": "Cobertura de capas",
    "Animals reaching the layer": "Animales que alcanzan la capa",
    "Glucose transporter by layer": "Transportador de glucosa por capa",
    "Glucose transporter": "Transportador de glucosa",
    "Transporter on the ion pump": "Transportador sobre la bomba iónica",
    "Fraction of transporter": "Fracción del transportador",
    "GFAP by layer and stage": "GFAP por capa y etapa",
    "GFAP by layer": "GFAP por capa",
    "described, not tested: one control animal was sectioned": "descrito, no contrastado: se seccionó un solo animal control",
    "GFAP depth centroid": "Centroide de profundidad de GFAP",
    "GFAP inside mid-depth": "GFAP por dentro de la mitad del espesor",
    "Fraction of GFAP": "Fracción de GFAP",
    "Layer thickness": "Grosor de capa",
    "Thickness (µm)": "Grosor (µm)",
    "Sections that do not fit": "Cortes que no encajan",
    "robust z": "z robusta",
    # --- short panel titles -----------------------------------------------
    "Body mass": "Masa corporal",
    "Body-weight gain": "Ganancia de peso corporal",
    "Weight-gain rate": "Tasa de ganancia de peso",
    "Age at endpoint": "Edad al punto final",
    "Peak fasting glycaemia": "Glicemia máxima en ayuno",
    "Fasting glycaemia": "Glicemia en ayuno",
    "IPGTT AUC": "ABC del PTGIP",
    "Intake by stage": "Ingesta por etapa",
    "Retinal lamination": "Laminación retiniana",
    "Laminar profile": "Perfil laminar",
    "Layer sampling": "Muestreo de capas",
    "Glucose transporters": "Transportadores de glucosa",
    # Shorter than the literal phrase, which ran off the page from the
    # right-hand column of Figure 2; the axis names both markers in full.
    "Transporter–ATPase overlap": "Solapamiento con ATPasa",
    "GFAP by stage": "GFAP por etapa",
    "GFAP radial extension": "Extensión radial de GFAP",
    "Outlier screen": "Cribado de atípicos",
    "Trehalose-treated eye": "Ojo tratado con trehalosa",
    "Vehicle-treated eye": "Ojo con vehículo",
    "Contralateral design": "Diseño contralateral",
    "allocation × imaging registry": "asignación × registro de imágenes",
    "Treatment vs interocular variation": "Tratamiento frente a variación interocular",
    "DAPI (internal control)": "DAPI (control interno)",
    "Sample sizes by sex": "Tamaños muestrales por sexo",
    "animals per cell": "animales por celda",
    "Excluded": "Excluidos",
    # --- Supplementary Figure 2, tissue assays ----------------------------
    "Visceral fat mass": "Masa grasa visceral",
    "Serum insulin": "Insulina sérica",
    "Descriptive pairs only": "Pares descriptivos",
    "Retinal catalase": "Catalasa retiniana",
    "Retinal TBARS": "TBARS retinianas",
    "Catalase, paired eyes": "Catalasa, ojos pareados",
    "TBARS, paired eyes": "TBARS, ojos pareados",
    "Catalase against TBARS": "Catalasa frente a TBARS",
    "Catalase vs TBARS": "Catalasa frente a TBARS",
    "Assay coverage": "Cobertura de ensayos",
    "Fat mass (g)": "Masa grasa (g)",
    "Insulin (ng/mL)": "Insulina (ng/mL)",
    "Catalase (mU/mg protein)": "Catalasa (mU/mg proteína)",
    "TBARS (nmol/mg protein)": "TBARS (nmol/mg proteína)",
    "Other": "Otros",
    # --- Supplementary Figure 3, phenotyping ------------------------------
    "Feature availability": "Disponibilidad de rasgos",
    "DBSCAN radius": "Radio de DBSCAN",
    "Variance explained": "Varianza explicada",
    "Component loadings": "Cargas de los componentes",
    "DBSCAN clusters": "Grupos de DBSCAN",
    "Projection by stage": "Proyección por etapa",
    "Cluster composition": "Composición de los grupos",
    "Cluster profiles": "Perfiles de los grupos",
    "standardised means": "medias estandarizadas",
    "mean of the standardised feature": "media del rasgo estandarizado",
    "Share of total variance": "Proporción de la varianza total",
    "Loading on the component": "Carga sobre el componente",
    "complete animals per feature set": "animales completos por conjunto de rasgos",
    "filled = measured": "relleno = medido",
    "C57BL/6 animals": "Animales C57BL/6",
    "C57BL/6, by stage": "C57BL/6, por etapa",
    "adjusted Rand index": "índice de Rand ajustado",
    "clusters": "grupos",
    "unassigned": "sin asignar",
    "silhouette": "silueta",
    "Cluster": "Grupo",
    "Noise": "Ruido",
    "Loading": "Carga",
    "IPGTT AUC": "ABC del PTGIP",
    "Weight-gain rate": "Tasa de ganancia de peso",
    "Growth rate": "Tasa de crecimiento",
    "Peak glycaemia": "Glicemia máxima",
    "Food intake": "Ingesta de alimento",
    "Water intake": "Ingesta de agua",
    "Glycosuria": "Glucosuria",
    "at the knee": "en el codo",
    "min samples": "muestras mínimas",
    "sections": "cortes",
    "oriented": "orientados",
    "animals": "animales",
    "orientation landmark": "referencia de orientación",
    "GFAP beyond the endfoot band": "GFAP más allá de la banda de pies terminales",
    "Fraction of the retina": "Fracción de la retina",
    "DAPI-only cues match the GFAP landmark": "los criterios de DAPI coinciden con la referencia de GFAP",
    "flagged on two or more endpoints": "señalados en dos o más variables",
    "with a depth axis": "con eje de profundidad",
    "by layer": "por capa",
    "Depth (0 inner": "Profundidad (0 interno",
    "0 inner": "0 interno",
    "1 outer": "1 externo",
    "inner": "interno",
    "outer": "externo",
    "sections": "cortes",
    "section": "corte",
    # --- area-fraction axis labels, written out in full -------------------
    # These are full phrases rather than words so that the Spanish reads as
    # Spanish; a word-by-word substitution produced "Transportador area /
    # corte area", which is neither language.
    "Transporter\u207a area / section area": "Área Transportador\u207a / área del corte",
    "ATPase\u207a area / section area": "Área ATPasa\u207a / área del corte",
    "GFAP\u207a area / section area": "Área GFAP\u207a / área del corte",
    "DAPI\u207a area / section area": "Área DAPI\u207a / área del corte",
    "Transporter\u207a area / layer area": "Área Transportador\u207a / área de la capa",
    "ATPase\u207a area / layer area": "Área ATPasa\u207a / área de la capa",
    "GFAP\u207a area / layer area": "Área GFAP\u207a / área de la capa",
    "DAPI\u207a area / layer area": "Área DAPI\u207a / área de la capa",
    "Transporter\u207a area that is ATPase\u207a": "Área Transportador\u207a que es ATPasa\u207a",
    "Fraction of GFAP\u207a area beyond ILM": "Fracci\u00f3n del área GFAP\u207a m\u00e1s all\u00e1 de la MLI",
    "Layer / retinal thickness": "Grosor de la capa / grosor retiniano",
    "Other cages": "Otras jaulas",
    # --- Figure 3, the paired design --------------------------------------
    "SMA length / area (mm/mm²)": "Longitud de SMA / área (mm/mm²)",
    "Median distance to SMA (µm)": "Distancia mediana a SMA (µm)",
    "Tissue distant from SMA": "Tejido alejado de SMA",
    "Avascular tissue": "Tejido avascular",
    "Tissue > 50 µm from SMA": "Tejido a > 50 µm de SMA",
    "What each animal can answer": "Qué puede responder cada animal",
    "Treated vs\nvehicle": "Tratado vs\nvehículo",
    "Same agent\nboth eyes": "Mismo agente\nambos ojos",
    "One eye\nonly": "Sólo un\nojo",
    "Treated vs vehicle": "Tratado vs vehículo",
    "Same agent, both eyes": "Mismo agente, ambos ojos",
    "One eye only": "Sólo un ojo",
    "Treatment against side difference": "Tratamiento frente a diferencia de lado",
    "transverse section": "corte transversal",
    "wholemount": "montaje plano",
    "Is the treatment difference bigger than a side difference?": "¿Supera la diferencia del tratamiento a la diferencia de lado?",
    "best endpoint": "mejor variable",
    "GFAP displacement from SMA": "Desplazamiento de GFAP respecto de SMA",
    "Displacement (µm)": "Desplazamiento (µm)",
    "Left eye": "Ojo izquierdo",
    "Right eye": "Ojo derecho",
    "Transporter": "Transportador",
    "DAPI": "DAPI",
    # --- Supplementary Figure 1, the stage contrast ------------------------
    "Abandoned grouping": "Agrupación abandonada",
    "animals per cell": "animales por celda",
    "too few to test": "insuficiente para contrastar",
    "Set aside": "Apartados",
    "smallest group": "grupo menor",
    "not interpretable": "no interpretable",
    # --- statistical vocabulary ------------------------------------------
    "One-way ANOVA": "ANOVA de una vía",
    "Two-way ANOVA": "ANOVA de dos vías",
    "Kruskal-Wallis": "Kruskal-Wallis",
    "floor": "suelo",
    "Holm": "Holm",
    "Mann-Whitney": "Mann-Whitney",
    "exact, Holm-adjusted": "exacta, ajuste de Holm",
    "Holm-adjusted": "ajuste de Holm",
    "BH-adjusted": "ajuste de BH",
    "not attainable": "no alcanzable",
    "mean ± SD": "media ± DE",
    "median": "mediana",
    "dots": "puntos",
    "n.s.": "n.s.",
    "interaction": "interacción",
    "Nominal": "Nominal",
    "Exploratory": "Exploratorio",
}


def _apply(text: str, table: Mapping[str, str]) -> str:
    # The text is kept as pieces, each marked once it is a translation, and a
    # later, shorter entry searches only the untranslated pieces.
    pieces = [(text, False)]
    for src in sorted(table, key=len, reverse=True):
        if not src:
            continue
        out = []
        for piece, done in pieces:
            if done or src not in piece:
                out.append((piece, done))
                continue
            parts = piece.split(src)
            for j, part in enumerate(parts):
                if part:
                    out.append((part, False))
                if j < len(parts) - 1:
                    out.append((table[src], True))
        pieces = out
    return "".join(piece for piece, _ in pieces)


_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")


def _spanish_decimals(text: str) -> str:
    """Use the decimal comma, but never inside an identifier such as `p = 0.03`."""
    parts = []
    for token in re.split(r"(\s+)", text):
        if token.startswith(("p", "q", "P", "Q")) or "e-" in token or "/" in token:
            parts.append(token)
        else:
            parts.append(_DECIMAL.sub(",", token))
    return "".join(parts)


def translate_figure(
    fig: Figure, extra: Mapping[str, str] | None = None, *, decimals: bool = False
) -> int:
    """Rewrite every Text artist of `fig` in place. Returns how many changed.

    Panel letters (a single upper-case character) are left alone so that a
    Spanish reader and an English reader cite the same panel.
    """
    table = dict(GENERIC)
    if extra:
        table.update(extra)
    changed = 0
    # Tick labels set through `set_xticklabels` are regenerated from a
    # formatter every time the figure is drawn, so editing their Text artists
    # alone is silently undone at save time. Matplotlib has used more than one
    # formatter class for this, so rather than matching a class the labels are
    # read back and re-applied. Only axes with an explicit FixedLocator are
    # touched, so automatic numeric ticks keep adapting to the data.
    fig.canvas.draw()
    for ax in fig.get_axes():
        for axis, getter, setter in (
            (ax.xaxis, ax.get_xticklabels, ax.set_xticklabels),
            (ax.yaxis, ax.get_yticklabels, ax.set_yticklabels),
        ):
            if not isinstance(axis.get_major_locator(), FixedLocator):
                continue
            labels = [t.get_text() for t in getter()]
            if not any(labels):
                continue
            new_labels = []
            for label in labels:
                out = _apply(label, table)
                if decimals:
                    out = _spanish_decimals(out)
                new_labels.append(out)
            if new_labels != labels:
                setter(new_labels)
                changed += sum(a != b for a, b in zip(labels, new_labels))

    for artist in fig.findobj(Text):
        original = artist.get_text()
        if not original or (len(original) == 1 and original.isalpha()):
            continue
        new = _apply(original, table)
        if decimals:
            new = _spanish_decimals(new)
        if new != original:
            artist.set_text(new)
            changed += 1
    return changed
