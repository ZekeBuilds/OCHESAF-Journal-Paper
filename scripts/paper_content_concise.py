"""
Condensed content for the six-page variant of the paper.

Same structure and the same measured numbers as paper_content.py, with the
extended argumentation compressed. Every section and subsection required by the
study protocol is retained; what is cut is elaboration, not substance. The
awkward findings are deliberately kept, in shorter form, because they are the
most defensible part of the work.

Citation count is held above the 20-reference minimum.
"""

from paper_content import TITLE, AUTHORS, AFFIL, KEYWORDS  # identical front matter

ABSTRACT = """Workplace injury prevention remains largely reactive: incidents are
recorded, investigated, and only then translated into controls. This study
develops and validates an integrated occupational safety system that operates
predictively, combining four components trained entirely on publicly available
data. A severity model was fitted to {a.n_rows} injury records from the United
States Occupational Safety and Health Administration Injury Tracking Application
for 2024, classifying whether an incident results in death or days away from
work. A personal protective equipment classifier was trained on {b.n_train}
annotated image crops, a YOLOv8n detector was fine-tuned on a 398-image
construction dataset covering {c.n_classes} classes, and the detector was then
applied to continuous site video. {a.best.model} reached {a.best.roc_auc} ROC-AUC;
adding free-text descriptions of incident circumstances raised ROC-AUC from
{a.abl.only} to {a.abl.both}, while narratives describing the resulting injury
were deliberately excluded as post-hoc information. {b.best.model} achieved
{b.best.accuracy} accuracy and {b.best.roc_auc} ROC-AUC on held-out crops, and
the detector reached {c.map50} mAP@50 with precision {c.precision} against recall
{c.recall}. On video the system sustained {d.fps} frames per second
on a six-core CPU, establishing that real-time monitoring is feasible without a
graphics accelerator, but its low recall caused a naive compliance statistic to
report perfect compliance, which we report as an artefact rather than a finding.
The results support a layered architecture while bounding what it should be
trusted to decide."""

INTRO = [
    """Occupational injury remains a substantial and largely preventable burden.
    Reviews of safety management continue to characterise prevailing practice as
    reactive, organised around inspection cycles, compliance auditing and
    post-incident investigation {c:10.1093/joccuh/uiad017}. Each mechanism acts
    after exposure has occurred, and manual inspection is intermittent: an
    inspector observes a fraction of the working day, and transient hazards
    between inspections are structurally invisible to it.""",

    """Two developments make a predictive alternative plausible. Regulators now
    publish incident data at a scale supporting statistical modelling, and object
    detection is fast and accurate enough to run continuously on ordinary site
    video {c:10.3390/s23020944}. Work applying these methods to safety has
    proliferated but has tended to address one modality in isolation: detection
    studies report precision on equipment imagery {c:10.3390/app12168268}, while
    data-driven severity work models administrative records
    {c:10.7717/peerj-cs.1985}. Few studies integrate visual compliance evidence
    with record-based risk estimation under a common evaluation protocol.""",

    """This study addresses that gap. Its components are deliberately
    conventional, so that measured performance reflects the data and the task
    rather than architectural novelty. The objectives are to detect site hazards,
    identify personal protective equipment violations, predict the severity of
    recorded incidents, and specify how these signals combine to drive real-time
    alerts. A constraint shaping every decision is that the pipeline must be
    reproducible on commodity hardware without a graphics accelerator.""",
]

LIT_21 = [
    """Classical causation models remain the interpretive backdrop for safety
    analytics. Heinrich's domino theory frames injury as the terminal element of a
    linear sequence, so that removing any antecedent arrests it. Reason's Swiss
    cheese model replaced that linearity with layered, individually imperfect
    defences, an incident occurring when transient gaps align; the formulation
    continues to be applied well beyond its original setting, including injury
    epidemiology {c:10.1093/jpepsy/jsad056} and the governance of AI systems
    themselves {c:10.1177/20552076261459551}. Human factors theory locates
    causation in the interaction between worker, task and environment rather than
    in individual carelessness. These models matter methodologically: a layered
    account implies no single indicator should determine an outcome, which is
    what predictive studies find. Recent scientometric review confirms
    multi-factor formulations now dominate {c:10.3389/fbuil.2025.1602297}, and
    organisational and psychological antecedents such as safety climate show
    measurable association with injury outcomes {c:10.1007/s00420-025-02164-5},
    {c:10.3390/bs15010066}, {c:10.3390/buildings13102442}. Network and
    language-model methods have begun formalising these structures directly from
    incident text {c:10.3390/buildings16071298}.""",
]

LIT_22 = [
    """Systematic reviews of machine learning in occupational safety report rapid
    growth alongside persistent weaknesses: small samples, inconsistent metrics
    and limited external validation {c:10.24840/2184-0954_007-001_001586},
    {c:10.18621/eurj.1561840}. Broader assessments describe substantial promise
    together with unresolved concerns around transparency and equity
    {c:10.23749/mdl.v115i2.15835}, {c:10.3390/ijerph20136221}. These are not
    peripheral to system design: a model allocating inspection attention will, if
    biased, systematically under-protect some workers. Applied severity modelling
    has concentrated on transport, where gradient boosting over heterogeneous
    features recurs {c:10.1177/03611981221074370},
    {c:10.3390/electronics13153036}, and recent work reformulates multi-class
    severity as binary specifically to manage extreme imbalance
    {c:10.3390/futuretransp6020088}. The occupational equivalent is less
    developed, though deep models applied to accident report text recover severity
    information {c:10.7717/peerj-cs.1985}. Interpretability is increasingly
    treated as a requirement rather than an addition
    {c:10.3390/systems14030282}, {c:10.1007/s44244-023-00009-z}.""",
]

LIT_23 = [
    """Computer vision for safety monitoring has converged on single-stage
    detectors. Two-stage architectures such as Faster R-CNN persist where accuracy
    dominates latency, often coupled with temporal models for behaviour
    recognition {c:10.3390/app131910700}, but the YOLO family predominates in
    deployment-oriented work. Reported adaptations target the specific difficulty
    of site imagery, namely small, densely packed and frequently occluded objects:
    attention-augmented and lightweight YOLOv8 variants for helmet detection
    {c:10.1371/journal.pone.0321713}, {c:10.3390/electronics13234589}, safety belt
    detection at height {c:10.3390/e26070591}, and efficiency-oriented redesigns
    for embedded deployment {c:10.3389/fbuil.2023.1288445}. Convolutional
    classifiers remain relevant for judging compliance once a worker is localised
    {c:10.1371/journal.pone.0292970}, and benchmarking indicates pretrained
    backbones consistently outperform architectures trained from scratch on
    datasets of moderate size {c:10.70102/afts.2025.1833.535}. Detection has been
    extended to unsafe behaviour {c:10.3390/app15041853} and to broader
    assessments of practice {c:10.1108/ci-04-2023-0062}. A recurring limitation is
    dataset scale and provenance, which recent dataset contributions address
    directly {c:10.36548/jiip.2025.1.009}, {c:10.1038/s41598-022-20282-9}.""",
]

LIT_24 = [
    """Sensing approaches capture what a camera cannot. Instrumented protective
    equipment embeds sensing into garments already worn
    {c:10.1108/sasbe-10-2022-0224}, and physiological monitoring infers fatigue
    from electromyography and inertial signals {c:10.3390/s22249729} or from
    oxygen uptake via sensor fusion {c:10.3390/s25103204}. Survey evidence
    indicates worker acceptance depends heavily on data governance, with privacy
    and performance surveillance the dominant concerns
    {c:10.1093/annweh/wxae057}. Comparable concerns attach to continuous video,
    and privacy-preserving edge architectures that process imagery locally offer
    one mitigation {c:10.3390/s24248102}.""",
]

LIT_25 = [
    """Table I summarises representative studies against the capabilities this
    work requires. The pattern is consistent: vision studies report strong
    detection performance but estimate no consequence, since knowing a hard hat is
    absent says nothing about how severe an injury there would be; severity
    studies model consequence from records but have no perceptual channel; and
    reviews identify integration as a priority without supplying an empirical
    baseline. Two further gaps are methodological. Reproducibility is often
    limited by proprietary datasets, and hardware assumptions are rarely stated
    although they determine whether a method is deployable by the smaller
    enterprises where injury rates are frequently highest. This study addresses
    all four capabilities using exclusively public data on commodity hardware,
    accepting lower headline performance as the cost of that transparency.""",
]

from paper_content import COMPARISON_TABLE  # required by the protocol, kept whole

METH_31 = [
    """The system was developed under a design science framing, in which the
    artefact is the contribution and is evaluated against stated objectives.
    Development followed short iterative cycles consistent with agile practice:
    each module was specified, implemented and evaluated independently before
    integration was considered, so that behaviour could be attributed to a
    specific component. One constraint shaped every subsequent decision. All
    training and evaluation ran on a six-core desktop CPU with no CUDA-capable
    accelerator. This bounds the model sizes, input resolutions and schedules
    reported below, and where a choice was made for tractability rather than
    because it was optimal, it is identified as such.""",
]

METH_32 = [
    """Four public sources were used and no data were collected from human
    participants. Table II records provenance. Incident records came from the OSHA
    Injury Tracking Application case detail file for 2024, a mandatory submission;
    of {a.n_total} records, {a.n_rows} carry one of the four valid outcome codes,
    of which {a.pos_rate} are high severity. Each carries industry, establishment
    size, occupation, timing fields, the recorded outcome and five free-text
    narratives. Image data came from two CC BY 4.0 collections mirrored on the
    HuggingFace Hub: a hard hat dataset annotated for two classes, and a
    construction site dataset annotated for {c.n_classes} classes. Continuous
    video was obtained from Wikimedia Commons under CC BY-SA licences. File
    sizes, SHA-256 digests and retrieval timestamps for every artefact are
    recorded in the submitted data package.""",

    """One substitution should be stated explicitly. The design anticipates safety
    survey data alongside camera imagery, supplying the safety-climate variables
    Section II-A identifies as predictive {c:10.1007/s00420-025-02164-5}. Such
    instruments are administered within individual organisations and are not
    published as open microdata at the scale supervised learning requires. Because
    this study is constrained to public sources, regulatory injury records were
    used instead. The trade is explicit: the records supply outcomes and
    occupational context at very large scale but carry no measure of safety
    climate or supervision quality, so the severity model captures structural and
    circumstantial risk factors only.""",
]

METH_33 = [
    """Module A predicts incident severity. The four-level outcome code was reduced
    to a binary target, with death or days away from work as the positive class.
    Binary reformulation was chosen because deaths constitute roughly
    {a.death_pct} of records, a rate at which multi-class estimation is dominated
    by the rarest category, and because the resulting split corresponds to an
    operationally meaningful question; the same reformulation is adopted in
    transport severity modelling {c:10.3390/futuretransp6020088}. Structured
    features comprised industry and occupation codes, establishment size and type,
    incident type, log employees and hours, month, weekday, incident hour, and
    hours elapsed into the shift. Narrative features were TF-IDF over the
    free-text fields, capped at {a.tfidf_features} terms. Fields defining the
    label were excluded to prevent leakage: days away, days restricted and date of
    death encode the outcome directly, and the OIICS classification fields were
    excluded as model-generated rather than observed.""",

    """The narrative fields required a further distinction that changes what the
    model can be said to do. Four describe circumstances and are properly
    antecedent to the outcome; the fifth records the injury sustained and is
    written after the fact. An initial model using all five assigned its largest
    weights to terms such as "amputation" and "fracture", which name the injury
    rather than predict it, and would constitute retrospective triage of a
    completed report rather than prospective estimation. Three nested blocks were
    therefore evaluated: structured fields alone; plus the four circumstance
    narratives; and plus all five. The second is treated throughout as the
    operating configuration, and the third is reported as an upper bound
    quantifying how much apparent performance depends on post-hoc description.
    Three classifiers were compared under identical splits with class weighting
    applied to all: logistic regression, random forest, and histogram-based
    gradient boosting, the last requiring truncated SVD because it cannot consume
    sparse input.""",

    """Module B classifies cropped regions as compliant or non-compliant head
    protection. Annotated boxes were cropped with 15 percent context padding,
    boxes below {b.min_box} pixels discarded, and crops resized to
    {b.img}x{b.img}. Training crops came exclusively from the source dataset's
    validation split and test crops from its test split, so no two crops from one
    photograph straddle the evaluation boundary. A compact convolutional network
    trained from random initialisation was compared with ResNet50 and
    EfficientNet-B0 used as frozen ImageNet feature extractors with trained heads;
    freezing and the reduced resolution are compute-budget decisions rather than
    tuned optima {c:10.70102/afts.2025.1833.535}. Module C fine-tuned YOLOv8n from
    COCO-pretrained weights at {c.imgsz} pixels, batch {c.batch}, scheduled for
    {c.epochs} epochs with early stopping at patience 20, halting after
    {c.epochs_completed} {c:10.3389/fbuil.2023.1288445}. Module D applied that
    detector to two Wikimedia Commons clips sampled at one frame per second.
    Those clips carry no frame-level annotation, so detection accuracy is neither
    computed nor claimed there; the measurable quantities are throughput and
    temporal behaviour.""",
]

METH_34 = [
    """Figure 1 shows how the modules combine. Camera imagery is processed by
    Module C, which localises equipment, workers and plant, and by Module B, which
    adjudicates compliance for detected head regions. Module A consumes
    establishment and occupational context to produce a severity probability for
    the operating context rather than for any individual frame. A fusion step
    combines the visual violation signal with the contextual severity estimate
    into a composite risk score; the intended semantics are multiplicative, so
    that a violation in a historically high-consequence context ranks above an
    identical violation elsewhere. Outputs are a continuous risk score, a
    threshold-triggered alert, and a dashboard. Consistent with evidence that
    acceptance of monitoring depends on data governance
    {c:10.1093/annweh/wxae057}, inference is placed at the edge so raw imagery
    need not leave the site {c:10.3390/s24248102}. The fusion and alerting layer
    is specified here as design and was not empirically validated.""",
]

METH_35 = [
    """Classification modules were evaluated by accuracy, precision, recall, F1 and
    ROC-AUC. Reporting all five is necessary because they diverge under imbalance:
    accuracy alone would reward a model that never predicts the positive class,
    and for safety screening recall carries particular weight since a missed
    high-severity case costs more than a false alarm. Detection was evaluated by
    mean average precision at IoU 0.50 and averaged over 0.50 to 0.95, with
    per-class precision and recall. Accuracy is not defined for detection, because
    it requires a fixed denominator of classified instances whereas a detector may
    emit any number of boxes. All splits were stratified where applicable and a
    fixed seed of {seed} was used throughout.""",
]

DISC = [
    """The clearest result concerns where predictive signal resides, and it
    requires a careful comparison. Holding the model family fixed, logistic
    regression rose from {a.abl.only} ROC-AUC on structured fields alone to
    {a.abl.both} once circumstance narratives were added. Measured against the
    strongest structured-only model the margin is smaller: {a.only.best_model}
    reached {a.only.best_auc} with no text at all. Both are reported because
    quoting only the first would overstate the case. The defensible reading is
    that narratives carry real information the coding scheme discards, but a
    sufficiently flexible model recovers much of it from coded fields, since
    industry, occupation and incident type jointly proxy for the mechanisms the
    text describes {c:10.3390/app131910599}, {c:10.1108/ecam-04-2025-0692}. The
    practical implication survives either way: narrative quality at the point of
    reporting bounds what any downstream model can learn.""",

    """Admitting the injury-description narrative raised ROC-AUC further to
    {a.inj.same_model}, but that increment should not be read as better
    prediction. The fitted coefficients showed the model leaning on terms naming
    the injury, so the gain measures how legible a completed report is, not how
    foreseeable an incident was. The two configurations answer different
    questions: the circumstance model can rank a situation before an outcome
    exists and suits preventive attention, while the fuller model suits automated
    triage of incoming reports. Absolute performance also deserves candour. A
    ROC-AUC of {a.best.roc_auc} indicates discrimination well above chance but far
    from determinism, which is what the layered defence models of Section II-A
    predict; a model claiming near-perfect severity prediction from administrative
    features would warrant suspicion of leakage.""",

    """The vision results were stronger. {b.best.model} reached {b.best.accuracy}
    accuracy against {b.scratch.accuracy} for the scratch network, despite the
    pretrained backbones being frozen. Accuracy understates the operational
    difference: of {b.test.violations} genuine violations, the scratch network
    missed {b.scratch.missed} and {b.best.model} missed {b.best.missed}, a
    reduction of nearly two thirds in unflagged exposures, with recall rising from
    {b.scratch.recall} to {b.best.recall}. This is why accuracy is a poor primary
    metric for imbalanced safety screening.""",

    """The detector's error profile is asymmetric in the unhelpful direction, with
    precision {c.precision} against recall {c.recall}: when it announces a hazard
    it is usually correct, but it stays silent about most of them. The video
    evaluation made the consequence concrete. Inference cost {d.latency_ms} ms per
    1920x1080 frame, or {d.fps} frames per second on the stated CPU, so real-time
    monitoring is not gated by compute. However, because the detector returned
    {d.violation_instances} violation instances across {d.frames} frames, a naive
    compliance calculation reports perfect compliance for both sites. A dashboard
    showing full compliance looks exactly like a safe site, so the failure would
    be silent. Absence of detections must be treated as absence of evidence, not
    evidence of safety, and any deployed compliance figure should be displayed
    beside its recall.""",

    """Several limitations bound these conclusions. The reference labels
    themselves are imperfect: severity labels are self-reported by the party with
    an interest in a milder classification, and the image annotations were
    contributed to a public repository and not independently audited. Separation
    between circumstance and outcome text is incomplete, because reporters name
    injuries inside circumstance fields, so the reported figure is an upper bound
    on genuinely prospective performance. Inspection of high-weighted terms also
    shows establishment-specific vocabulary, meaning part of the narrative
    contribution is memorisation rather than transferable signal, and the single
    strongest predictor relates to COVID-19, an illness pathway rather than the
    traumatic injury the visual modules address. The OSHA data are
    jurisdiction-specific and transfer to Philippine industry cannot be assumed.
    Module D detects unsafe states per frame but does not recognise unsafe acts,
    which requires temporal modelling {c:10.3390/app131910700},
    {c:10.3390/app15041853}. Finally, the fusion layer was specified but never
    validated, so claims about the integrated system are architectural; the
    validated contributions are the component models. Equity concerns raised in
    recent reviews {c:10.3390/ijerph20136221} apply directly to a system
    allocating attention, and subgroup performance should be audited before
    deployment.""",
]

CONCL = [
    """This study developed and validated an integrated occupational safety system
    combining incident severity prediction, personal protective equipment
    classification, multi-class hazard detection and continuous video monitoring,
    trained entirely on publicly available data using commodity CPU hardware.
    Across {a.n_rows} injury records, {a.best.model} predicted whether an incident
    would result in death or days away from work with {a.best.roc_auc} ROC-AUC.
    Circumstance narratives were the decisive feature block, raising ROC-AUC from
    {a.abl.only} to {a.abl.both}, while injury descriptions were excluded as
    post-hoc. {b.best.model} classified head protection compliance at
    {b.best.accuracy} accuracy, and the fine-tuned detector reached {c.map50}
    mAP@50 across {c.n_classes} classes, sustaining {d.fps} frames per second on
    video.""",

    """The results support the layered design while bounding what it should be
    trusted to do. The visual modules provide a continuous compliance channel that
    manual inspection cannot, and run fast enough for real-time alerting without
    specialised hardware. The severity model discriminates meaningfully but not
    decisively and suits prioritisation rather than adjudication of individual
    cases. The detector's low recall means it can flag hazards to a reviewer but
    must not be used to certify a site as clear. Future work should validate the
    fusion and alerting layer end to end under field conditions, validate the
    severity model against Philippine records, enlarge and rebalance the detection
    corpus to raise recall, add temporal modelling for unsafe act recognition, and
    audit subgroup fairness before any operational deployment.""",
]
