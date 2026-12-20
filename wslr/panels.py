"""Public label identifiers, not participant data or distributed atlas images."""

_CORTEX = (
    ("bankssts", 1001), ("caudalanteriorcingulate", 1002),
    ("caudalmiddlefrontal", 1003), ("cuneus", 1005), ("entorhinal", 1006),
    ("fusiform", 1007), ("inferiorparietal", 1008), ("inferiortemporal", 1009),
    ("isthmuscingulate", 1010), ("lateraloccipital", 1011),
    ("lateralorbitofrontal", 1012), ("lingual", 1013),
    ("medialorbitofrontal", 1014), ("middletemporal", 1015),
    ("parahippocampal", 1016), ("paracentral", 1017),
    ("parsopercularis", 1018), ("parsorbitalis", 1019),
    ("parstriangularis", 1020), ("pericalcarine", 1021),
    ("postcentral", 1022), ("posteriorcingulate", 1023),
    ("precentral", 1024), ("precuneus", 1025),
    ("rostralanteriorcingulate", 1026), ("rostralmiddlefrontal", 1027),
    ("superiorfrontal", 1028), ("superiorparietal", 1029),
    ("superiortemporal", 1030), ("supramarginal", 1031),
    ("frontalpole", 1032), ("temporalpole", 1033),
    ("transversetemporal", 1034), ("insula", 1035),
)
DK34_REFERENCE = tuple("ctx_" + name for name, _ in _CORTEX)
DK36_TARGETS = DK34_REFERENCE + ("hippocampus", "amygdala")
DK36_REFERENCE = DK36_TARGETS
DK36_LABELS = {"ctx_" + name: (label, label + 1000) for name, label in _CORTEX}
DK36_LABELS.update({"hippocampus": (17, 53), "amygdala": (18, 54)})
CSF_LABELS = (4, 5, 14, 15, 24, 43, 44, 72)
PANEL_ID = "dk36-all-gray-matter-reference_36-bilateral-targets_v2"
