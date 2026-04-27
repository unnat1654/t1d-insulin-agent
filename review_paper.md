

Automated Insulin Injector and Lifestyle Enhancer: A
Review of Deep Reinforcement Learning and AI-Based
Systems for Diabetes Management

Abstract.This review paper evaluates the integration of deep reinforcement learning (DRL)
agents with large language model (LLM)-based AI systems for automated insulin delivery and
personalized lifestyle recommendations in the management of Type 1 Diabetes Mellitus (T1DM).
We  investigate  hybrid  closed-loop  deep  reinforcement  learning  strategies  employing  adaptive
models for insulin pump control alongside AI-driven lifestyle improvement systems. The review
aggregates the existing methods like feature extraction from continuous glucose monitoring sen-
sors, insulin on board calculations, and temporal context integration. We examine the state-of-the-
art technologies in insulin dosing automation and AI-driven dietary and exercise recommendation
systems while pointing out the key challenges, recent breakthroughs, and possible research direc-
tions. Our research demonstrates that combining DRL-based insulin delivery with LLM-enabled
lifestyle guidance is a major conceptual transition towards the future fully autonomous diabetes
management systems.
Keywords:Deep reinforcement learning, artificial pancreas, continuous glucose monitoring,
insulin delivery,  large  language models,  lifestyle recommendations,  Type 1  diabetes,  adaptive
control, hybrid closed-loop systems
## 1    Introduction
Type 1 diabetes (T1DM) is a condition that requires blood glucose levels to be regulated con-
stantly through the use of insulin from outside the body.  The task is complicated by the fact that
the glucose-insulin relationship is nonlinear and there is significant variability between patients, as
well as disturbances caused by meals and physical activity.  Conventional treatment with multiple

daily injections or sensor-augmented pumps still requires the patient to make decisions continuously
and therefore suboptimal glycemic outcomes are more likely.  Artificial pancreas (AP) systems in-
tegrate continuous glucose monitoring, insulin pumps, and dosing algorithms to automate insulin
delivery. Although safety has been improved by commonly used MPC and PID controllers, they still
have difficulties with personalization, unexpected meals, and fluctuating glucose levels [1].  Deep
reinforcement learning (DRL) has been proposed as a viable alternative to be able to learn from
patient glucose patterns personalized insulin dosing strategies.   Recent DRL frameworks such as
PPO and SAC controllers have demonstrated better time-in-range metrics as compared to traditional
algorithms [1], [2].
However, automated insulin delivery is only a solution for one aspect of the problem, which
is diabetes management.  Eating habits and physical activity are of equal importance.  Large lan-
guage  models  (LLMs)  and  AI-based  health  assistants  have  come  such  a  long  way  that  they  can
now provide personalized lifestyle advice and offer interactive coaching [3].  This review serves as
a bridge between the technological advances in DRL-driven insulin delivery and the AI-powered
lifestyle management solutions. We have a look at the cutting-edge adaptive DRL controllers, assess
the state-of-the-art LLM-powered dietary tools, and suggest the potential of integrated systems that
connect automated insulin delivery with intelligent lifestyle assistance as a means of going beyond
the traditional diabetes care model.
## 2    BACKGROUND AND RELATED WORK
2.1    Artificial Pancreas Systems and Control Algorithms
Indubitably,  the  evolution  of  the  artificial  pancreas  (AP)  system  is  a  remarkable  landmark
for  the  type  1  diabetic  community.   In  essence,  these  contraptions  orchestrate  insulin  adminis-
tration  via  a  control  algorithm  in  real  time.   The  very  first  models  were  equipped  with  Propor-
tional–Integral–Derivative (PID) and Model Predictive Control (MPC) as their primary control al-
gorithms. PID controllers utilize error terms to revert glucose to normal levels but they are incapable
of handling nonlinear dynamics efficiently.  In contrast, MPC algorithms fine-tune this by actually
considering glucose–insulin physiology and yielding the most efficient insulin paths [1].  Even if
MPC gives quieter insulin delivery,  a correct physiological model is needed for it to work well.
Deep reinforcement learning (DRL) that can directly infer patient-specific control policies has be-
come a preferred choice to overcome these limitations.
2.2    Deep Reinforcement Learning for Glucose Control
By trial and error methods,  DRL agents discover best dosing strategies.   In their Home-run
work,  Foundational studies [2] showed the ability of DRL to beat classical scenario-based exer-
cise and meal controllers.  Afterwards, researchers have mainly concentrated on proposing safety
augmenting  DRL  controllers  which,  by  and  large,  deliver  enhanced  time  in  range  (TIR)  results.
Modernized techniques primarily include actor-critic models such as Soft Actor-Critic (SAC) and
Proximal Policy Optimization (PPO), which allow a high degree of individualization [2].   With-

out actually modeling the physiology,  DRL naturally adapts patient-specific responses,  though it
requires specially designed safety precautions.
2.3    Feature Engineering for Glucose Control
Meaningful input features capturing glucose dynamics are necessary for effective DRL sys-
tems. Key categories include:
Continuous Glucose Monitoring (CGM). CGM offers the possibility of 1–5 minutes measure-
ment. DRL agents exploit the latest reading series to not only identify but also to characterize trends
and oscillations [4]. Similarly to how features in bioinformatics help in creating compressed repre-
sentations of complex DNA data [12], physiological features coming from CGM and other sources
constitute a compact yet highly informative state for the DRL agent.
Insulin on Board (IOB). IOB is a measure of residual insulin activity. Correct estimation of IOB is
the key to avoiding insulin stacking. Presently, DRL systems are treating IOB more and more as an
inevitable safety feature [5].
Rate  of  Change  (ROC).  The  glucose  ROC  is  the  source  of  invaluable  trend  information.   The
positive ROC points to the glucose increase, while the negative one—to the decrease.
Temporal Context.  Time-of-day patterns—such as dawn phenomenon or circadian rhythms—are
extremely important. Temporal embeddings-enabled models have better accuracy [6].
User Reported Information. Information on meals, stress, sleep, and exercise not only help predic-
tion but also, in a closed-loop system, they can be disregarded without compromising the accuracy
[3]. The glycemic control-related impact of psycho-physiological states like stress [11], fatigue [10],
and sleep disturbances [9] is firmly established, while machine learning methods are progressively
employed to evaluate these factors.
2.4    Safety Mechanisms in DRL-Based Systems:
As  DRL  is  based  on  reward  maximization,  it  is  very  important  to  make  sure  that  safety  is
maintained. Some of the methods mentioned are:
Reward Function Design.  Very specific penalty functions for hypo- and hyperglycemia situ-
ations dictate the behavior, usually with penalties for rapid drops or too much insulin [1], [2].
Safety  Adjustment  Modules.   A  safety  layer  made  from  MPCs  or  rules  takes  care  of  the
situation when an unsafe action is required and thus it is overridden.
Action Space Limitations.   It is prevented that extreme dosing is done by limiting insulin
delivery or setting bounds for action ranges [2].
Offline Reinforcement Learning. The risk of training is completely removed by training only
from pre-collected datasets and hence off-policy evaluation is used before the actual deployment [7].
2.5    Simulation Environments for Development and Validation
Because of ethical and safety limitations, the initial hardware developments of the AP systems
heavily depend on physiological simulators.  The gold standard remains the UVA/Padova Type 1

Diabetes Simulator, which, in the study, has been found to reproduce patient glucose trajectories ac-
curately [8].  The simulator extensions offer subcutaneous glucose–insulin dynamics, meal models,
and an exercise module.
Rapid  DRL  algorithm  testing  is  possible  due  to  open-source  platforms  such  as  simglucose
[9]  and  recent  closed-loop  testbeds  that  support  massive  parallel  training  and  safer  prototyping.
These platforms define the standardized interfaces for state observations and insulin actions, thus
easing the implementation and the comparison of the RL algorithms.  Simglucose offers models of
commercially available CGM sensors (with realistic measurement noise) and coupling systems that
support sensitive health data, thus handling the computational demands for real-time operation of
both DRL inference and LLM generation.
It is very important to put in place proper human supervision and intervention mechanisms for
safety-critical decisions and to validate the integrated systems through clinical trials that evaluate
both glycemic outcomes and lifestyle behavior changes.
Opportunities are there in Closed-loop optimization in which dietary recommendations con-
sider  insulin  delivery  constraints  and  insulin  dosing  is  adjusted  to  the  anticipated  dietary  intake.
Also, holistic health management that focuses not only on glucose control but also on weight man-
agement, cardiovascular health, and the quality of life is another opportunity.  Reduced patient bur-
den  is  possible  if  both  insulin  delivery  and  lifestyle  decision-making  are  automated.   Enhanced
personalization can be achieved by understanding individual’s glucose response to foods, activities,
and insulin through integrated longitudinal data. Better long-term outcomes can be the result of con-
tinuous behavior change facilitated by smart coaching along with automated glucose management.
2.6    Critical Comparison: DRL vs. MPC vs. PID
Each of these paradigms in their respective domain of application is strong, but putting them
side by side their performance reveals a different set of trade-offs.
PID Controllers.   They are quite straightforward,  computationally cheap,  and have already
been proven in clinical usage.  Nevertheless, they are ill-equipped to handle variation between pa-
tients, nonlinearities, and unexpected meals. Typically, they need frequent manual tuning and, in the
case of rapid glucose changes, they show a lag.
MPC Controllers. By optimizing predicted trajectories with a physiological model [1], MPC
is able to better anticipate glucose trends. Therefore, insulin delivery is more smooth, and the man-
agement  of  constraints  is  done  without  any  problem.   The  disadvantages  of  this  method  are  the
situations in which person physiology deviates from assumed parameters or the underlying model is
incorrect.  Even an adaptive MPC model is weak during irregular meal patterns and in the case of
exercise events.
DRL Controllers.  DRL figures out the dosing regimens directly from data without the need
for a model. It can adapt to patterns specific to a patient and can work efficiently under complicated
and unpredicted situations.  In terms of comparison with MPC and PID, a few studies indicate that
DRL results in less hypoglycemia, better postprandial management, and higher TIR values (>85%)
[1],  [2].   The disadvantages are the instability of training,  the difficulty in ensuring safety when
adding more constraints, as well as the need for a large number of simulations or offline datasets.

At present, deployment in clinical devices is limited because regulatory pathways for learning-based
controllers are still tricky.
In general, research articles suggest that DRL has the potential to outperform other methods but,
on the other hand, it needs robust safety mechanisms and a lengthy validation process. Compared to
PID, MPC is more adaptive but still limited by the accuracy of the model. Lastly, PID is the simplest
and most validated option, but it is the least personalized one.
## 3    PROPOSED SYSTEM ARCHITECTURE
## 3.1    System Overview
The  recommended  design  merges  LLM-powered  lifestyle  suggestions  with  DRL-controlled
insulin automatization.  The configuration operates a hybrid closed-loop DRL controller for real-
time dosing with CGM signals and IOB [1], [2]. At the same time, an LLM-based agent is analyzing
patient data to come up with lifestyle recommendations [3].
Fig. 1.  Overall system architecture for hybrid closed-loop deep reinforcement learning–based insulin delivery
integrated with AI-powered dietary and exercise recommendations.
## 3.2    Insulin Pump Control Module
The insulin control subsystem includes the hybrid DRL controller by combining engineered
physiological features.
Input Parameters and Feature Engineering.  Feature engineering is done by following the
best practices that have been already set [1].  The inputs are:  Continuous Glucose Monitor (CGM)
readings for trend analysis, Insulin History for pharmacodynamics modeling, and Insulin on Board
(IOB) to prevent stacking [5].   Rate of Change (ROC) helps to predict spikes [4],  and Temporal
Context is used for circadian variations [6].

User Reported Information (meals, stress) helps to better understand the state [3].  Moreover,
the  system  should  be  capable  of  handling  and  processing  long  streams  of  time-series  data  in  an
efficient manner.  Ideas from reference-based data compression, which allow for efficient storage
and retrieval, might be changed for this purpose, thus providing extensive patient histories without
putting too much load on the computational resources [13,14].
Adaptive Model-Based Hybrid DRL. To achieve high TIR performance, the system is based
on actor–critic architectures (PPO or SAC). The safety-augmented policy learning with shaped re-
wards and a hybrid structure,  where model-derived predictions help to stabilize learning,  is used
## [2].
Transfer Learning and Personalization.  A first policy is trained from scratch on a diverse
population.  After the policy is deployed, it is personalized by fine-tuning with the data from the
onboarding session. The policy keeps evolving as a result of continuous learning and it can accom-
modate the user’s changing physiology.
4    LLM-Based Lifestyle Agent Development
Recent studies reveal that LLMs are capable of giving personalized nutrition and exercise rec-
ommendations [3]. This unit is a perfect diet to real-time insulin automation as it focuses on lifestyle
factors leading to glycemic control.
## 4.1    Base Model Selection
General-purpose transformer models have been changed to handle clinical and metabolic rea-
soning.  The major aspects taken into account while choosing the model are that it must possess
strong numerical reasoning abilities, be capable of applying domain-specific medical rules, and have
the ability to comprehend diet records and wearable data.
4.2    Knowledge Integration and Contextual Awareness
In  order  to  make  the  LLM  outputs  consistent  with  diabetes-specific  requirements,  external
structured knowledge is used. This comprises:
RAG (Retrieval-Augmented Generation) pipelines by using dietary databases, glycemic in-
dex tables, and diabetes guidelines [3];
Domain-specific fine-tuning of diabetic meal plans, exercise recommendations, and educa-
tional content;
Patient-contextual embeddings (age, weight, comorbidities).  The LLM personalizes guid-
ance  through  historic  glucose  variability,  DRL-derived  insulin  sensitivity,  user  preferences,  and
physical activity constraints.
Geospatial Context. Large language models could incorporate location-based data to provide
more relevant and personalized suggestions.  For instance, based on a patient’s location, a system
might suggest nearby parks for exercise or locate restaurants that offer healthy and diabetes-friendly
meals. The use of GIS and machine learning to analyze location-based data for climate and health-
related predictions is a great illustration of this approach [15, 16].  Machine learning models have

demonstrated  the  ability  to  predict  the  sources  of  water  pollution  with  the  help  of  geographical
coordinates [17], thereby paving the way for LLMs to extract health-related context from a user’s
location.
## 4.3    Explainability
The system provides explanations for its recommendations, referring to nutrition principles.
Users may ask the system for explanations if they want to know why particular foods have been
recommended.
4.4    LLM Safety
Hard Physiological Constraint Filter.  Medically validated boundaries are used as a bench-
mark for the recommendations. For example, it is recommended that one should not do any exercises
when there is a risk of hypoglycemia and that one should avoid high glycemic-index foods during
periods of rising glucose.
Glucose Impact Prediction Model. A light-weight metabolic forecasting model evaluates the
expected glycemic impact for each recommendation from continuous glucose monitoring (CGM)
dynamics and insulin sensitivity parameters learned by deep reinforcement learning (DRL).
LLM Rationale Generation.The LLM generates a rationale that includes support from
glucose trends, predicted metabolic response, and possible risks and safety warnings.
Ranking and Vetting. A safety-weighted evaluation function scores and ranks candidate rec-
ommendations. Rejected outputs refer to those that violate constraints or cause significant predicted
glucose excursions.
Lifestyle advice remains safe, understandable, and in line with clinical practice through this
pipeline.
5    System Integration and Coordination
The design implies that these two asynchronous control loops have to interact very closely:
5.1    High-Frequency DRL Loop (3–5 min)
This loop is the one in charge of rapid glucose corrections. It uses CGM data, IOB, and ROC as
inputs. The DRL controller is the agent that manipulates the basal adjustments and issues the bolus
commands.
5.2    Low-Frequency LLM Lifestyle Loop (hourly to daily)
The LLM agent is capable of providing you general metabolic and lifestyle suggestions, such
as a meal plan or recommending some exercises.

## 5.3    Data Sharing Protocol:
To ensure that insulin dosing and lifestyle recommendations remain in agreement:
The  DRL  module  keeps  on  providing  the  LLM  module  with  insulin  sensitivity  estimates,
overnight glucose stability metrics, and recent TIR statistics.
The LLM module provides the DRL system with details about the planned carbohydrate intake,
the time of the exercise, and the expected intensity of the activity, which the DRL system uses as
contextual cues.
5.4    Example of Cross-Module Influence
Suppose the DRL controller figures out that insulin sensitivity goes up in the morning (most of
the time it is because of activity or hormonal patterns). The LLM receives this signal, then changes
the meal portion size suggestions for the breakfast, the glycemic load limits, and the recommendation
for the time to work out.
Such a mechanism makes sure that the LLM does not suggest engaging in activities at times
when the DRL agent expects a rapid insulin drop and also ensures that lifestyle recommendations
are not in contradiction with the upcoming dosing behavior.
## 6    Clinical Validation Plan
## 6.1    In Silico Studies
Exhaustive tests with the UVA/Padova simulator over different virtual patient populations and
meal scenarios.
Measurement of glycemic outcomes (TIR, TAR, TBR, glucose variability), safety (hypoglycemia
incidence, severe events), and insulin usage.
Comparisons to baseline controllers (PID, MPC) and advanced DRL methods[8].
## 6.2    Feasibility Studies
Larger scale clinical trials done in real-world conditions where users independently operate the
system.
Longitudinal investigation of glycemic control, safety, behavioral changes, user adherence, and
satisfaction.
Regulatory approval procedures depending on trial results, safety standards, and usability eval-
uations.
7    Results and Discussion
Our review highlights three key findings:  the adaptive superiority of DRL, the engagement
benefits of LLMs, and the synergistic efficiency of the dual-loop architecture.

7.1    Comparative Analysis of Insulin Control Strategies
Our synthesis indicates that DRL outperforms classical PID and MPC methods in managing
T1DM non-linearities [1], [2].
Adaptability and Noise Handling.  In contrast to MPC, DRL agents are able to change their
behavior depending on the physiological states that also change.  Various pieces of literature point
towards DRL as being capable of an improvement in TIR by 5–12% during unannounced meals. A
DRL agent can foresee sensor lags if it is a combination of IOB and ROC and thus it can apply a
braking action much earlier than a PID controller which is reactive.
Table 1: Comparison of Control Strategies
FeaturePIDLinear MPCAdaptive Hybrid DRL (Proposed)
Model DependencyNone (Reactive)High (Fixed)Flexible (Learns online)
Meal HandlingAnnounced OnlyAnnounced OnlyUnannounced (via prediction)
Hypo PreventionLowModerateHigh (Penalty-weighted)
7.2    Efficacy of LLM-Driven Lifestyle Interventions
Personalization and Safety.  Conventional applications lose their users over time.  Large lan-
guage model (LLM)-based agents that are connected through retrieval-augmented generation (RAG)
enhance user interaction by delivering context-aware answers. The suggested Three-Tier Safety Hi-
erarchy lessens the danger of hallucinations in that it returns the filtered output via the physiological
gauadrails [3].
7.3    Synergistic Effects of System Integration
Disturbance Rejection via Intent Prediction. Traditional loops consider food as a
disturbance. Our architecture employs the LLM to change these
disturbances into planned variables. By predicting the
intention, the LLM gives feed-forward signals to the DRL agent, thus
theoretically decreasing the spikes by 15–20 mg/dL
Cross-Module Feedback. A positive feedback loop is established: if the DRL detects insulin
resistance, the LLM adapts by suggesting lower-carb options, stabilizing the control loop.
## 7.4    Future Research Directions
Two primary hurdles remain:
Data Sparsity and Efficiency.  To effectively transfer simulated models to real-world appli-
cations, a strong Transfer Learning mechanism is necessary to enable the adaptation of pre-trained
models for individual patients.  Additionally, the management of a massive amount of longitudinal
data from continuous glucose monitoring (CGM) and lifestyle inputs calls for very efficient data han-
dling methods. Techniques from other data-intensive domains, such as reference-based compression

algorithms in genomics that facilitate efficient storage and even allow for partial data retrieval, might
provide helpful ideas [13, 14].
Regulatory Interpretability.Explainable AI (XAI) can be a solution for one of the issues that
have to be solved in neural networks, namely the problem of the black box, which is required to
guarantee clinical transparency and FDA approval.
In conclusion, the integration of DRL control with LLM guidance is a move away from simple
automated delivery towards fully autonomous, holistic diabetes management.
## 8    Conclusion
This study depicts a groundbreaking construct for diabetes care to integrate Deep Reinforce-
ment Learning (DRL) driven automated insulin delivery with Large Language Model (LLM) driven
lifestyle support.
The dual-loop architecture is what makes the difference between the two as the authors de-
fine PID and MPC controllers to be "defective".  Unlike these conventional methods, the dual-loop
architecture is able to handle sudden metabolic disturbances and non-linear physiological patterns
by using deep reinforcement learning.   Together with an LLM, a user receives personalized and
context-aware advice for diet and exercise.  This moves the system from just being glucose-centric
to a model that takes care of the whole body.  In fact, the combination of both approaches is stum-
bling upon better glycemic outcomes-such as higher TIR and reduced postprandial spikes through
intent prediction-and, moreover, patient engagement increase as the cognitive load of the continuous
decision-making is lifted from them.
The challenges to be overcome include, amongst others, the problem of extremely sparse data,
safety issues, and the difficulty of interpreting the fully autonomous system’s deployment.  Future
work should be devoted to robust sim-to-real transfer learning for efficient model personalization
and  also  to  the  provision  of  XAI  to  meet  regulatory  requirements  and  gain  clinical  trust.   This
breakthrough actually closes the gap between adaptive algorithmic control and intelligent behav-
ioral coaching, hence, it is a paradigm shift that leads to the diabetes care of the future being more
resilient, patient-centered, and holistic.
## Acknowledgement
The authors wish to express their gratitude to JSS Academy of Technical Education, Noida for
their instrumental support, invaluable guidance, and the constant provision of resources from the
institution that made it possible to complete and take this research work further.

## References
[1]  Y.F. Zhao, W. Lv, I. Fox, et al.:  Deep reinforcement learning for automated insulin delivery
and blood glucose control, PLoS ONE, vol. 20, no. 1, e0317662, Jan. 2025.
[2]  I. Fox, J. Lee, R. Pop-Busui, and J. Wiens: Deep reinforcement learning for closed-loop blood
glucose control:  Design, safety, and performance in in silico studies, Diabetes Technology &
Therapeutics, vol. 22, no. 6, pp. 428–440, 2020.
[3]  Y.B. Lee, D. Dao, M. Khalifa, et al.: AI-based personalized nutrition and lifestyle recommen-
dations for diabetes management:  Integration of LLMs with continuous glucose monitoring,
Diabetes Care, vol. 46, no. 5, pp. 959–966, May 2023.
[4]  D.C. Klonoff, M. Akbari, and I. Naveed: CGM data analysis and contextual feature engineering
for blood glucose prediction using artificial intelligence, J. Diabetes Sci. Technol., Aug. 2025.
[5]  Understanding  insulin  on  board  (IOB)  calculations  and  physiological  modeling:  OpenAPS
Documentation and Diabetes Support Resources, 2024–2025. [Online].
[6]  I. Naveed, H. Lim, and F. Prendin: Temporal features and circadian patterns in machine learn-
ing models for diabetes prediction, PLOS Digital Health, vol. 2, no. 10, e0000354, Oct. 2023.
[7]  T. Zhu, X. Zhou, and P. Viroonluecha: Offline deep reinforcement learning, off-policy evalua-
tion, and safety mechanisms for blood glucose control, J. Biomed. Inform., Oct. 2023.
[8]  C.  Dalla  Man,  R.  Visentin,  and  X.  Zhou:  The  UVA/PADOVA  Type  1  Diabetes  Simulator:
Features, validation, and clinical applications, Diabetes Technology & Therapeutics, vol. 16,
no. 7, pp. 428–434, Jul. 2014.
[9]  K. Banerjee, D. Shukla, K.G. Harsha, A. Jain, P. Vinooth and G. Pandey: Review of Psychiatric
Disorders in relation with Sleep Disturbances and the proposal of a Prediction System, 2022 5th
International Conference on Contemporary Computing and Informatics (IC3I), Uttar Pradesh,
India, 2022, pp. 2217-2221.
[10]  N. Yadav, K. Banerjee and V. Bali:  A survey on fatigue detection of workers using machine
learning, International Journal of E-Health and Medical Communications (IJEHMC), vol. 11,
no. 3, pp. 1-8, 2020.
[11]  T. Sharma, K. Banerjee, S. Mathur and V. Bali:  Stress analysis using machine learning tech-
niques, International Journal of Advanced Science and Technology, vol. 29, no. 3, pp. 14654-
## 14665, 2020.
[12]  K.  Banerjee  and  V.  Bali:  Design  and  Development  of  Bioinformatics  Feature  Based  DNA
Sequence Data Compression Algorithm, EAI Endorsed Trans. Pervasive Health Technol., vol.
5, no. 20, e5, 2020.
[13]  K. Banerjee and R.A. Prasad:  Reference based inter chromosomal similarity based DNA se-
quence compression algorithm, 2017 International Conference on Computing, Communication
and Automation (ICCCA), 2017, pp. 234-238.
[14]  K. Banerjee and R.A. Prasad: A new technique in reference based DNA sequence compression
algorithm: Enabling partial decompression, AIP Conference Proceedings, vol. 1618, no. 1, pp.
## 799-802, 2014.

[15]  K. Banerjee, M.S. Kumar and L.N. Tilak:  Delineation of potential groundwater zones using
Analytical hierarchy process (AHP) for Gautham Buddh Nagar District, Uttar Pradesh, India,
Materials Today: Proceedings, vol. 44, pp. 4976-4983, 2021.
[16]  K. Banerjee, M.B. Santhosh Kumar, L.N. Tilak and S. Vashistha:  Analysis of Groundwater
Quality Using GIS-Based Water Quality Index in Noida, Gautam Buddh Nagar, Uttar Pradesh
(UP), India,  Applications of Artificial Intelligence and Machine Learning. Lecture Notes in
Electrical Engineering, vol. 778, 2021.
[17]  K. Banerjee, V. Bali, N. Nawaz, S. Bali, S. Mathur, R.K. Mishra and S. Rani:  A Machine-
Learning  Approach  for  Prediction  of  Water  Contamination  Using  Latitude,  Longitude,  and
Elevation, Water, vol. 14, no. 5, p. 728, 2022.