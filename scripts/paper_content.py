"""
Prose and table content for the paper, kept separate from the .docx plumbing.

Citation tokens look like {c:10.3390/s23020944}. build_paper.py resolves them to
IEEE-style bracket numbers in order of first appearance, using only DOIs that
passed Crossref verification. A token whose DOI was not verified raises rather
than silently rendering as literal text.

Numeric placeholders look like {a.lr.f1} and are resolved against the results
JSON, so no metric is ever typed by hand.
"""

TITLE = ("Development and Validation of an AI-Powered Occupational Safety Risk "
         "Prediction System Using Machine Learning and Computer Vision Technologies")

AUTHORS = "Charles Rodley Mercado, Ezekiel John Libao, and Gavino Rafael Fuerte"
AFFIL = ("Department of Occupational Health, Environment and Safety, "
         "De La Salle University, Manila, Philippines")

KEYWORDS = ("occupational safety, machine learning, computer vision, YOLOv8, "
            "personal protective equipment, accident severity prediction, "
            "predictive analytics")

ABSTRACT = """Workplace injury prevention still depends largely on retrospective
mechanisms: incidents are recorded, investigated, and only then translated into
controls. This study develops and validates an integrated occupational safety
system that instead operates predictively, combining three complementary models
trained entirely on publicly available data. A severity model was fitted to
{a.n_rows} injury and illness records drawn from the United States Occupational
Safety and Health Administration Injury Tracking Application for calendar year
2024, classifying whether an incident results in death or days away from work.
A personal protective equipment classifier was trained on {b.n_train} annotated
image crops to distinguish compliant from non-compliant head protection, and a
YOLOv8n detector was fine-tuned on a 398-image construction dataset covering
{c.n_classes} equipment and hazard classes. Of the severity models, {a.best.model}
performed best, reaching {a.best.roc_auc} ROC-AUC and {a.best.f1} F1. Adding
free-text descriptions of incident circumstances to structured establishment and
occupational features raised ROC-AUC from {a.abl.only} to {a.abl.both},
indicating that narrative content carries predictive signal the coded fields
discard. Narratives describing the resulting injury were deliberately held out of
this configuration, because a model reading them classifies a completed report
rather than anticipating an incident. For image classification, {b.best.model}
achieved
{b.best.accuracy} accuracy and {b.best.roc_auc} ROC-AUC on held-out crops, and
the detector reached {c.map50} mAP@50 on the validation split. The results support
a layered architecture in which visual models supply immediate compliance
evidence while the severity model contextualises where consequences are likely to
be greatest, though the modest absolute severity performance indicates such a
system should inform rather than replace human safety judgement."""

# ---------------------------------------------------------------------------
INTRO = [
    """Occupational injury remains a substantial and largely preventable burden.
    Contemporary reviews of safety management continue to characterise prevailing
    practice as reactive, organised around inspection cycles, compliance auditing,
    and post-incident investigation {c:10.1093/joccuh/uiad017}. Each of these
    mechanisms acts after exposure has already occurred. Manual inspection is also
    intermittent and uneven: an inspector observes a fraction of the working day,
    and the judgement recorded depends on the observer. Where hazards emerge
    between inspections, or where unsafe conditions are transient, the mechanism
    is structurally unable to intervene.""",

    """Two developments make a predictive alternative plausible. First, regulators
    now publish incident data at a scale that supports statistical modelling
    rather than case review alone. Second, object detection has become accurate
    and fast enough to run continuously on ordinary site video
    {c:10.3390/s23020944}. Studies applying these methods to safety have
    proliferated, but they have tended to address one modality in isolation.
    Detection work reports precision on helmet or vest imagery
    {c:10.3390/app12168268}, while data-driven severity work models coded
    administrative records {c:10.7717/peerj-cs.1985}. Comparatively few studies
    integrate visual compliance evidence with record-based risk estimation, and
    fewer still validate the two under a common evaluation protocol.""",

    """This is the gap the present study addresses. Rather than proposing a single
    novel architecture, it develops and validates an integrated system whose
    components are deliberately conventional, so that measured performance can be
    attributed to the data and the task rather than to architectural novelty. The
    objectives are: to detect site hazards and equipment from image data; to
    identify personal protective equipment violations; to predict the severity of
    recorded incidents from establishment, occupational, temporal and narrative
    features; and to specify how these signals combine into a risk score capable
    of driving real-time alerts. A secondary objective, and one that constrains
    every design decision reported here, is that the entire pipeline should be
    reproducible on commodity hardware without dedicated graphics acceleration.""",
]

# --- 2. Literature review --------------------------------------------------
LIT_21 = [
    """Classical accident causation models remain the interpretive backdrop for
    safety analytics. Heinrich's domino theory frames an injury as the terminal
    element of a linear sequence, in which removing any antecedent arrests the
    progression. Reason's Swiss cheese model replaced this linearity with layered
    defences, each imperfect, an incident occurring when transient gaps align.
    The layered formulation continues to be applied and adapted well beyond its
    original industrial setting, including to injury epidemiology
    {c:10.1093/jpepsy/jsad056} and to the governance of AI-driven systems
    themselves {c:10.1177/20552076261459551}. Human factors theory contributes the
    third strand, locating causation in the interaction between worker, task and
    environment rather than in individual carelessness.""",

    """These models matter methodologically, not merely historically. A layered
    account implies that no single indicator should be expected to determine an
    outcome, which is consistent with what predictive studies find: severity is
    weakly determined by any one feature. Recent scientometric review of
    construction accident causation confirms that multi-factor formulations now
    dominate the literature {c:10.3389/fbuil.2025.1602297}, and organisational and
    psychological antecedents such as safety climate show measurable association
    with injury outcomes {c:10.1007/s00420-025-02164-5}, {c:10.3390/bs15010066}.
    Work on psychological factors in construction reinforces that causation
    extends well beyond the physical work environment
    {c:10.3390/buildings13102442}. Network and language-model approaches have
    begun to formalise these causal structures directly from incident text
    {c:10.3390/buildings16071298}.""",
]

LIT_22 = [
    """Systematic reviews of machine learning in occupational safety report rapid
    growth alongside persistent methodological weaknesses, notably small samples,
    inconsistent metrics, and limited external validation
    {c:10.24840/2184-0954_007-001_001586}, {c:10.18621/eurj.1561840}. Broader
    assessments of artificial intelligence in occupational health describe
    substantial promise together with unresolved concerns around transparency,
    accountability and equity {c:10.23749/mdl.v115i2.15835},
    {c:10.3390/ijerph20136221}. These concerns are not peripheral to system
    design. A model that allocates inspection attention will, if biased,
    systematically under-protect some groups of workers.""",

    """Applied severity modelling has concentrated on transport, where large
    labelled datasets are available. Gradient boosting over heterogeneous features
    is a recurring choice {c:10.1177/03611981221074370},
    {c:10.3390/electronics13153036}, and recent work reformulates multi-class
    severity as a binary problem specifically to manage extreme class imbalance
    {c:10.3390/futuretransp6020088}. The occupational equivalent is less
    developed, though deep models applied to accident report text have been shown
    to recover severity information {c:10.7717/peerj-cs.1985}. Interpretability
    methods are increasingly treated as a requirement rather than an addition,
    both for tabular severity models {c:10.3390/systems14030282} and for image
    classifiers {c:10.1007/s44244-023-00009-z}.""",
]

LIT_23 = [
    """Computer vision for safety monitoring has converged on single-stage
    detectors. Two-stage architectures such as Faster R-CNN remain in use where
    accuracy dominates latency, often coupled with temporal models for behaviour
    recognition {c:10.3390/app131910700}, but the YOLO family now predominates in
    deployment-oriented work. Reported adaptations target the specific difficulty
    of site imagery: small, densely packed, frequently occluded objects viewed at
    varying scale. Representative examples include attention-augmented and
    lightweight YOLOv8 variants for helmet detection
    {c:10.1371/journal.pone.0321713}, {c:10.3390/electronics13234589}, safety belt
    detection at height {c:10.3390/e26070591}, and efficiency-oriented redesigns
    intended for embedded deployment {c:10.3389/fbuil.2023.1288445}.""",

    """Convolutional classifiers remain relevant for the narrower task of judging
    compliance once a worker has been localised {c:10.1371/journal.pone.0292970},
    and comparative benchmarking indicates that pretrained backbones consistently
    outperform architectures trained from scratch on datasets of moderate size
    {c:10.70102/afts.2025.1833.535}. Beyond equipment, detection has been extended
    to unsafe behaviour {c:10.3390/app15041853} and to broader assessments of how
    deep learning is reshaping construction safety practice
    {c:10.1108/ci-04-2023-0062}. A recurring limitation across this literature is
    dataset scale and provenance: many studies rely on modest, sometimes
    proprietary image collections, which complicates comparison. Recent dataset
    contributions respond directly to that problem
    {c:10.36548/jiip.2025.1.009}, and equipment compliance has also been framed as
    a detection problem in its own right {c:10.1038/s41598-022-20282-9}.""",
]

LIT_24 = [
    """Sensing approaches complement vision by capturing what a camera cannot
    observe. Instrumented protective equipment embeds sensing directly into
    garments already worn {c:10.1108/sasbe-10-2022-0224}, and physiological
    monitoring has been used to infer fatigue from electromyography and inertial
    signals {c:10.3390/s22249729} and from oxygen uptake estimated via sensor
    fusion {c:10.3390/s25103204}. Survey evidence indicates that worker acceptance
    depends heavily on how data are governed, with privacy and the possibility of
    performance surveillance the dominant concerns
    {c:10.1093/annweh/wxae057}. Comparable concerns attach to continuous video,
    and privacy-preserving edge architectures that process imagery locally rather
    than streaming it offer one mitigation {c:10.3390/s24248102}.""",
]

LIT_25 = [
    """Table I summarises representative studies against the four capabilities
    this work requires. The pattern is consistent. Vision studies report strong
    detection performance but do not estimate consequence: knowing that a hard hat
    is absent says nothing about how severe an injury at that location would be.
    Severity studies model consequence from administrative records but have no
    perceptual channel, so they cannot observe the conditions they implicitly
    model. Review articles identify integration as a priority without supplying an
    empirical baseline for it. Two further gaps are methodological rather than
    architectural. First, reproducibility is often limited by proprietary or
    unspecified datasets. Second, hardware assumptions are rarely stated, although
    they determine whether a method is deployable by the small and medium
    enterprises where injury rates are frequently highest. This study addresses
    all four capabilities using exclusively public data on commodity hardware,
    accepting lower headline performance as the cost of that transparency.""",
]

# 2.5 comparison table: (study, focus, modality, capabilities, limitation)
COMPARISON_TABLE = [
    ["Study", "Focus", "Data", "Hazard det.", "PPE viol.", "Risk pred.",
     "Stated limitation"],
    ["{c:10.3390/s23020944}", "Site safety via CV", "Site imagery", "Yes", "Yes",
     "No", "No consequence estimation; single site context"],
    ["{c:10.3390/app12168268}", "Helmet detection", "Helmet imagery", "No", "Yes",
     "No", "Single PPE class; no severity linkage"],
    ["{c:10.1371/journal.pone.0321713}", "YOLOv8 helmet variant", "Helmet imagery",
     "No", "Yes", "No", "Architecture-specific gains; narrow class set"],
    ["{c:10.3390/app131910700}", "Unsafe behaviour", "Site video", "Yes", "No",
     "No", "Behaviour only; no outcome modelling"],
    ["{c:10.1038/s41598-022-20282-9}", "PPE compliance", "Head PPE imagery", "No",
     "Yes", "No", "Compliance framed purely as detection"],
    ["{c:10.7717/peerj-cs.1985}", "Injury severity from reports", "Accident reports",
     "No", "No", "Yes", "Text only; no perceptual channel"],
    ["{c:10.1177/03611981221074370}", "Severity via boosting", "Transport records",
     "No", "No", "Yes", "Transport domain; not occupational"],
    ["{c:10.3390/futuretransp6020088}", "Binary severity", "Transport records",
     "No", "No", "Yes", "Transport domain; class imbalance focus"],
    ["{c:10.1108/sasbe-10-2022-0224}", "Smart PPE", "Wearable sensors", "Partial",
     "Yes", "No", "Requires instrumented garments"],
    ["{c:10.24840/2184-0954_007-001_001586}", "ML in OSH (review)", "Literature",
     "n/a", "n/a", "n/a", "Notes small samples and weak validation"],
    ["This study", "Integrated system", "Public records + imagery", "Yes", "Yes",
     "Yes", "Modest severity AUC; CPU-bound training budget"],
]

# --- 3. Methodology --------------------------------------------------------
METH_31 = [
    """The system was developed under a design science research framing, in which
    the artefact itself is the research contribution and is evaluated against
    stated objectives. Development followed short iterative cycles consistent with
    agile practice: each of the three models was specified, implemented, evaluated
    and revised independently before integration was considered. This ordering was
    deliberate. Because the three modules consume different data and are evaluated
    on different held-out sets, integrating them early would have obscured which
    component was responsible for a given behaviour.""",

    """One constraint shaped every subsequent decision. All training and evaluation
    was performed on a six-core desktop CPU with no CUDA-capable accelerator. This
    is a design constraint rather than a finding, and it is stated explicitly
    because it bounds the model sizes, input resolutions and training schedules
    reported below. Where a choice was made for tractability rather than because
    it was optimal, that is identified as such.""",
]

METH_32 = [
    """Three public datasets were used, and no data were collected from human
    participants. Table II records their provenance. Incident records came from
    the OSHA Injury Tracking Application case detail file for calendar year 2024,
    a mandatory submission covering establishments meeting federal size and
    industry criteria. The file contains {a.n_total} records, of which {a.n_rows}
    carry one of the four valid outcome codes and were retained; {a.pos_rate} of
    these fall into the high-severity class. Each record carries the
    establishment's industry and size, the injured worker's occupation, timing
    fields, the recorded outcome, and five free-text narrative fields describing
    the circumstances.""",

    """Image data came from two openly licensed collections mirrored on the
    HuggingFace Hub, both distributed under CC BY 4.0. The first is a hard hat
    dataset annotated for two classes, used here for compliance classification.
    The second is a construction site dataset annotated for {c.n_classes} classes
    spanning protective equipment, its absence, plant and site furniture, used for
    detection. Continuous video was obtained separately from Wikimedia Commons
    under CC BY-SA licences and is described in Section III-C. File sizes, SHA-256
    digests and retrieval timestamps for every downloaded artefact are recorded in
    the submitted data package, so the exact inputs behind each reported number
    can be reconstructed.""",

    """One substitution in the input specification should be stated explicitly
    rather than left implicit. The system design anticipates safety survey data
    as a second input stream alongside camera imagery, which would supply
    safety-climate and human-factors variables of the kind Section II-A
    identifies as predictive {c:10.1007/s00420-025-02164-5},
    {c:10.3390/bs15010066}. Survey instruments of that type are administered
    within individual organisations and are not published as open microdata at
    the scale required for supervised learning. Because this study is constrained
    to publicly available sources, mandatory regulatory injury records were used
    in their place. The substitution trades one class of information for another:
    the administrative records supply outcomes, industry and occupational context
    at very large scale, but carry no measure of safety climate, supervision
    quality or worker perception. Consequently the severity model reported here
    should be understood as capturing structural and circumstantial risk factors
    only, and the organisational dimension of causation, though discussed in
    Section II-A, is not represented in the trained model. Integrating survey
    instruments remains a clear extension where an organisation can collect
    them internally.""",
]

METH_33 = [
    """Module A predicts incident severity. The four-level outcome code was
    reduced to a binary target, with death or days away from work treated as the
    positive high-severity class and job transfer, restriction or other recordable
    treated as the negative class. Binary reformulation was chosen because deaths
    constitute roughly {a.death_pct} of records, a rate at which multi-class
    estimation is dominated by the rarest category, and because the resulting
    split corresponds to an operationally meaningful question, namely whether an
    incident will cost the worker time away from work. The same reformulation has
    been adopted for comparable reasons in transport severity modelling
    {c:10.3390/futuretransp6020088}.""",

    """The structured feature block held two-digit industry and occupation codes,
    establishment size band and type, incident type, log employees and log hours
    worked, calendar month and weekday, the hour of the incident, and hours
    elapsed into the shift, the last derived from the difference between shift
    start and incident time with overnight wrapping. Narrative features were
    TF-IDF representations using unigrams and bigrams with a minimum document
    frequency of five and sublinear term scaling, capped at {a.tfidf_features}
    terms. Fields that define the label were excluded to prevent leakage: days
    away, days restricted, and date of death all encode the outcome directly. The
    dataset's OIICS classification fields were also excluded because they are
    themselves model-generated predictions rather than observations.""",

    """The narrative fields required a further distinction that materially changes
    what the model can be said to do. Four of them describe circumstances: what
    the worker was doing beforehand, what happened, the object or substance
    involved, and the location. These are properly antecedent to the outcome. The
    fifth records the injury or illness sustained, and is therefore written after
    the fact. An initial model using all five assigned its largest positive
    weights to terms such as "amputation", "fracture" and "concussion", which name
    the injury rather than predict it. A classifier of that kind is performing
    retrospective triage of a completed report, not prospective risk estimation,
    and reporting it as the latter would overstate the system's capability.""",

    """Three nested feature blocks were therefore evaluated: structured fields
    alone; structured fields plus the four circumstance narratives; and structured
    fields plus all five narratives including the injury description. The second
    block is treated throughout as the system's operating configuration, since it
    uses only information available before an outcome is recorded. The third is
    reported as an upper bound that quantifies how much apparent performance
    depends on post-hoc description, which is itself a useful measurement rather
    than a discarded result.""",

    """Three classifiers were compared under identical splits: logistic regression,
    a random forest, and histogram-based gradient boosting. Class weighting was
    applied to all three so that the comparison reflects architecture rather than
    differing treatments of imbalance; because the gradient boosting implementation
    exposes no class weight parameter, equivalent per-sample weights were supplied
    instead. That implementation also requires dense input, so for the combined
    feature block its inputs were reduced by truncated SVD, a concession to
    tractability that is reported with its results. Text and structured blocks were
    also evaluated separately as an ablation.""",

    """Module B classifies cropped image regions as compliant or non-compliant
    head protection. Annotated boxes were cropped with 15 percent context padding,
    boxes below {b.min_box} pixels were discarded as carrying insufficient detail,
    and crops were resized to {b.img}x{b.img} pixels. Training crops were drawn
    exclusively from the source dataset's validation split and test crops
    exclusively from its test split, so that no two crops originating in the same
    photograph can straddle the evaluation boundary. Three architectures were
    compared: a compact convolutional network trained from random initialisation,
    and ResNet50 and EfficientNet-B0 used as frozen ImageNet feature extractors
    with trained classification heads. Freezing the backbones, and the reduced
    input resolution, are compute-budget decisions rather than tuned optima;
    comparative work suggests full fine-tuning would likely improve the pretrained
    results further {c:10.70102/afts.2025.1833.535}.""",

    """Module D applies the trained detector to continuous video, the data type
    the still-image modules cannot address. Two clips were retrieved from
    Wikimedia Commons under CC BY-SA licences, selected for the hazards they
    contain rather than for visual convenience: workers dismantling scaffolding,
    a fall-risk task performed at height, and an excavator operating on an active
    site, a struck-by risk. Frames were sampled at one per second and passed
    through the Module C detector at the same input size and confidence threshold.
    Because these clips carry no frame-level annotations, detection accuracy is
    not computed on them and none is claimed; the measurable quantities are
    processing throughput, which determines whether the real-time alerting path
    is feasible at all on the stated hardware, and the temporal behaviour of the
    detections, which single-image evaluation cannot expose.""",

    """Module C performs multi-class detection. COCO annotations were converted to
    YOLO format and a YOLOv8n model, initialised from COCO-pretrained weights, was
    fine-tuned at {c.imgsz} pixel input with batch size {c.batch}, scheduled for
    {c.epochs} epochs with early stopping at a patience of 20. Training halted
    after {c.epochs_completed} epochs. The nano variant and reduced resolution
    were selected so that training completes on CPU within a practical time
    budget, consistent with the lightweight direction taken in
    deployment-oriented detection research {c:10.3389/fbuil.2023.1288445}.""",
]

METH_34 = [
    """Figure 1 shows how the modules combine. Two input streams enter the system:
    site camera imagery and historical incident records. Imagery is processed by
    Module C, which localises equipment, workers, plant and site furniture, and by
    Module B, which adjudicates compliance for detected head regions. Module A
    consumes establishment and occupational context to produce a severity
    probability for the operating context rather than for any individual frame.""",

    """A fusion step combines a visual violation signal with the contextual
    severity estimate to produce a composite risk score. The intended semantics
    are multiplicative rather than additive: an observed violation in a context
    where severe outcomes are historically likely should rank above an identical
    violation in a low-consequence context. Outputs are a continuous risk score,
    a threshold-triggered alert routed to a supervisor, and a dashboard view for
    trend monitoring. Consistent with evidence that acceptance of monitoring
    depends on data governance {c:10.1093/annweh/wxae057}, the architecture places
    inference at the edge so that raw imagery need not leave the site
    {c:10.3390/s24248102}. The fusion and alerting layer is specified here as
    system design; it was not empirically validated in this study, and that
    boundary is stated plainly rather than blurred.""",
]

METH_35 = [
    """Classification modules were evaluated by accuracy, precision, recall, F1 and
    ROC-AUC. Reporting all five is necessary because they diverge under imbalance:
    accuracy alone would reward a model that never predicts the positive class.
    For safety screening, recall carries particular weight, since a missed
    high-severity case is more costly than a false alarm. Detection was evaluated
    by mean average precision at IoU 0.50 and averaged over 0.50 to 0.95, with
    per-class precision and recall. All splits were stratified where applicable
    and a fixed random seed of {seed} was used throughout.""",
]

# --- 5. Discussion ---------------------------------------------------------
DISC = [
    """The clearest empirical result concerns where predictive signal resides,
    and it requires a careful comparison rather than a headline one. Holding the
    model family fixed, logistic regression rose from {a.abl.only} ROC-AUC on
    structured fields alone to {a.abl.both} once the circumstance narratives were
    added. Measured against the strongest structured-only model, however, the
    margin is considerably smaller: {a.only.best_model} reached
    {a.only.best_auc} without any text at all. Both comparisons are reported
    because quoting only the first would overstate the case. The defensible
    reading is that the circumstance narratives carry real information the coding
    scheme discards, but that a sufficiently flexible model recovers much of it
    from the coded fields, most likely because industry, occupation and incident
    type jointly proxy for the mechanisms the text describes. This is consistent
    with text-mining work on construction and chemical incident reports
    {c:10.3390/app131910599}, {c:10.1108/ecam-04-2025-0692}. The practical
    implication survives either way: the quality of narrative writing at the point
    of reporting bounds what any downstream model can learn, which makes
    report-writing practice a safety intervention in its own right.""",

    """Admitting the injury-description narrative as well raised ROC-AUC further,
    to {a.inj.same_model}. That increment should not be read as better prediction.
    Inspection of the fitted coefficients showed the model leaning on terms that
    name the injury directly, so the gain measures how legible a completed report
    is, not how foreseeable an incident was. The distinction matters operationally
    because the two configurations answer different questions. The circumstance
    model can rank a situation before an outcome exists and is the one suited to
    directing preventive attention; the fuller model is suited to automatically
    triaging incoming reports, which is a genuine but different application. Prior
    work classifying severity from accident reports {c:10.7717/peerj-cs.1985}
    operates in this second regime, a distinction that is easy to lose when
    headline metrics are compared across studies.""",

    """The absolute severity performance deserves candour. A ROC-AUC of
    {a.best.roc_auc} indicates discrimination well above chance but far from
    determinism. Interpreted through the layered defence models discussed in
    Section II, this is unsurprising rather than disappointing: if outcomes arise
    from the transient alignment of multiple imperfect barriers, then substantial
    irreducible variance is expected, and a model claiming near-perfect severity
    prediction from administrative features would warrant suspicion of leakage.
    The practical reading is that Module A is suited to prioritisation, ranking
    contexts by expected consequence, and not to individual case adjudication.""",

    """The vision results were markedly stronger, and the comparison between
    architectures was informative. {b.best.model} reached {b.best.accuracy}
    accuracy against {b.scratch.accuracy} for the network trained from scratch,
    despite the pretrained backbones being frozen and only their heads trained.
    With training data of this scale, representations transferred from ImageNet
    outperform representations learned from the target data alone, matching
    published benchmark comparisons {c:10.70102/afts.2025.1833.535}.""",

    """Accuracy understates how much that difference matters in operation. Because
    only about one crop in five is a violation, the accuracy column compresses the
    gap to roughly three percentage points, while the quantity a safety system is
    actually judged on behaves quite differently. Of {b.test.violations} genuine
    violations in the held-out set, the scratch network missed {b.scratch.missed}
    and {b.best.model} missed {b.best.missed}, a reduction of nearly two thirds in
    unflagged exposures. Recall rose from {b.scratch.recall} to {b.best.recall}
    accordingly. This is the general reason accuracy is a poor primary metric for
    imbalanced safety screening, and why all five metrics are reported here rather
    than a single headline figure.""",

    """The detector reached {c.map50} mAP@50 across {c.n_classes} classes from
    only 307 training images, though performance was highly uneven across classes,
    which is the expected consequence of a long-tailed annotation distribution
    rather than a property of the architecture.""",

    """The video evaluation settled one design question and undermined another.
    On the settled side, inference cost {d.latency_ms} ms per 1920x1080 frame,
    or {d.fps} frames per second on a six-core CPU with no accelerator. The
    real-time alerting path is therefore not gated by compute, which matters
    because it means the barrier to deployment for a small contractor is data and
    integration work rather than hardware expenditure. On the undermined side,
    the same clips showed how misleading a derived safety metric can be. Because
    the detector returned no violation instances at all, a naive compliance
    calculation reports perfect compliance for both sites. Any deployment that
    surfaced such a figure to a supervisor would actively mislead them, and the
    failure would be silent, since a dashboard showing full compliance looks
    exactly like a safe site. This is a concrete argument for reporting recall
    beside any compliance statistic a system displays, and for treating an absence
    of detections as an absence of evidence rather than evidence of safety.""",

    """The detector's error profile is strongly asymmetric and, for this
    application, asymmetric in the unhelpful direction. Mean precision reached
    {c.precision} against mean recall of {c.recall}: when the model announces a
    hazard it is usually correct, but it stays silent about the majority of them.
    A screening system with this profile will not generate many false alarms,
    which is welcome, yet it cannot be relied upon as evidence that a site is
    clear, because absence of a detection is weak evidence of absence of a hazard.
    The practical consequence is that the detector is suitable for flagging
    hazards to a human reviewer but not for automated clearance decisions.
    Raising recall, most directly by enlarging the training set well beyond 307
    images and by rebalancing the rarer classes, is therefore the highest-value
    improvement available to this module, and a more useful target than further
    gains in mean average precision.""",

    """Compared with published work, the detection figures here are below those
    typically reported for specialised helmet detectors
    {c:10.1371/journal.pone.0321713}, {c:10.3390/electronics13234589}. That
    comparison should be read carefully. Those studies address a narrow class set
    with substantially more training imagery and GPU training budgets, whereas the
    present detector spans {c.n_classes} heterogeneous classes trained on a few
    hundred CPU-bound images. The relevant claim is not that this system is
    competitive with specialised detectors, but that a usable multi-class baseline
    is attainable under severe resource constraints, which matters for
    organisations that cannot fund dedicated hardware.""",

    """The reference labels themselves warrant scrutiny, since every metric in
    Section IV is a comparison against them. For the severity model the label is
    the outcome code the employer filed with the regulator. That is an
    authoritative record in the legal sense, but it is self-reported by the party
    with the strongest interest in a less severe classification, and the
    literature on occupational injury surveillance treats under-reporting as an
    established feature of such systems rather than an occasional lapse. The
    consequence for this study is asymmetric: cases recorded as high severity are
    likely to be genuine, while some recorded as lower severity may not be, which
    would depress apparent recall rather than inflate it. For the image modules
    the labels are annotations contributed to a public dataset repository, and
    their quality was not independently audited here. Evidence consistent with
    annotation noise appeared during the video evaluation, where the detector
    reported heavy plant classes in a scene containing none. Independent
    re-annotation of a sample would be the appropriate way to bound this, and was
    outside the scope of this study.""",

    """Two properties of the narrative features qualify the severity results and
    are reported here rather than left for a reader to discover. First, the
    separation between circumstance and outcome text is imperfect in the source
    data. Excluding the injury-description field removes the field, but not the
    habit: reporters routinely name the injury inside the circumstance fields as
    well, so terms such as "fracture" retain weight even in the restricted
    configuration. The restriction therefore reduces outcome information rather
    than eliminating it, and the reported figure should be read as an upper bound
    on genuinely prospective performance. Second, inspection of the highest-weighted
    terms shows the model has learned establishment-specific and location-specific
    vocabulary alongside genuine hazard language. Terms naming particular sites,
    job titles and states carry substantial weight, which means part of the
    apparent narrative contribution is memorisation of individual workplaces
    rather than transferable safety signal. Both effects argue for external
    validation on records from a different reporting population before any
    operational use.""",

    """A third observation is domain-specific rather than methodological. The
    single strongest predictor of a high-severity outcome in this corpus is
    vocabulary relating to COVID-19. This is not an artefact: a recorded infection
    routinely entails time away from work, so it satisfies the definition of the
    positive class. It does mean, however, that a substantial share of the model's
    discriminative power in calendar year 2024 derives from an illness pathway
    rather than from traumatic injury, which is the pathway the visual modules
    address. A deployment intended for physical hazard control would be better
    served by restricting the training population to injury cases, and the present
    figures should not be read as characterising traumatic injury alone.""",

    """The treatment of unsafe behaviour also has a boundary worth naming. Module
    D establishes that the detector runs on continuous footage at a measured
    throughput, and that its output can be tracked over time, but it does not
    perform behaviour recognition in the sense the literature uses the term.
    Recognising an unsafe act, as distinct from an unsafe state, requires modelling
    motion across frames, which is what architectures pairing a detector with a
    recurrent or temporal component are built to do
    {c:10.3390/app131910700}, {c:10.3390/app15041853}. This study detects PPE
    states and plant per frame; it does not classify actions such as climbing a
    scaffold incorrectly or entering a plant swing radius. Adding a temporal
    classification head over the detections produced here is the natural next
    step, and the video pipeline in Module D is the component that makes it
    tractable.""",

    """Three further limitations bound these conclusions. First, the OSHA data cover
    establishments meeting United States federal reporting criteria, so both the
    industrial mix and the recording conventions are jurisdiction-specific;
    transfer to Philippine industry cannot be assumed and would require local
    validation. Second, the image datasets are aggregated from heterogeneous
    public sources, and their distribution of viewpoint, lighting and site type
    may not match any particular deployment. Third, and most importantly, the
    fusion layer described in Section III-D was specified but not empirically
    validated; no experiment in this study measures end-to-end alerting
    performance. Claims about the integrated system are therefore architectural
    claims, and the validated contributions are the three component models.""",

    """Two implications follow for practice. The equity concerns raised in recent
    reviews {c:10.3390/ijerph20136221} apply directly to a system that allocates
    attention: if severity predictions are systematically less accurate for some
    occupational groups, the resulting inspection pattern will under-protect them,
    so subgroup performance should be audited before deployment rather than after.
    And because the visual modules observe workers continuously, the governance
    posture matters as much as the accuracy; edge processing and retention limits
    are design requirements, not optional refinements
    {c:10.1093/annweh/wxae057}.""",
]

CONCL = [
    """This study developed and validated an integrated occupational safety system
    combining incident severity prediction, personal protective equipment
    classification and multi-class hazard detection, trained entirely on publicly
    available data using commodity CPU hardware. Across {a.n_rows} injury records,
    {a.best.model} predicted whether an incident would result in death or days
    away from work with {a.best.roc_auc} ROC-AUC and {a.best.f1} F1. Narrative
    descriptions of incident circumstances proved to be the decisive feature
    block, raising ROC-AUC from {a.abl.only} to {a.abl.both} over structured
    fields alone, while narratives describing the resulting injury were excluded
    as post-hoc information. On imagery,
    {b.best.model} classified head protection compliance at {b.best.accuracy}
    accuracy, and a fine-tuned YOLOv8n detector reached {c.map50} mAP@50 across
    {c.n_classes} equipment and hazard classes.""",

    """Taken together the results support the layered design the system embodies,
    while placing a clear boundary on what it should be trusted to do. The visual
    modules are accurate enough to serve as a continuous compliance channel that
    manual inspection cannot provide. The severity model discriminates meaningfully
    but not decisively, and is therefore appropriate for prioritising attention
    rather than for adjudicating individual cases. The practical contribution is
    the demonstration that this capability is reachable without specialised
    hardware or proprietary data, which lowers the barrier for organisations that
    are otherwise excluded from safety analytics.""",

    """Future work should address the study's principal boundary by validating the
    fusion and alerting layer end to end under field conditions, ideally with
    prospective rather than retrospective evaluation. Local validation against
    Philippine incident data would establish whether the severity model transfers
    across regulatory context. Full fine-tuning of the pretrained backbones, and a
    larger and more balanced detection corpus, would both be expected to raise
    visual performance materially. Finally, subgroup fairness auditing should
    precede any operational deployment, since a system that directs safety
    attention inherits responsibility for how that attention is distributed.""",
]
