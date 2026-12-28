"""Targeted source checks after the automated review of the frozen expansion."""
FIXES = {
    'test-003': (
        "I have an IFFCO Tokio Health Protector Assure policy. If a deductible applies to my claim, does that reduce my sum insured?",
        "No. The deductible applies before benefits become payable and does not reduce the sum insured.",
        "Removed an unsupported payout calculation."),
    'development-015': (
        "Cholamandalam MS Flexi Health add-on mein 15 din ki illness waiting period ke exceptions kya hain?",
        "Otherwise covered accident claims are exempt. The exclusion also does not apply after more than twelve months of continuous coverage.",
        "Clarified the add-on scope."),
    'development-074': (
        "National Insurance New National Parivar Mediclaim hospitalization and post-hospitalization reimbursement document deadlines",
        "For hospitalization, file within 15 days of hospital discharge. For post-hospitalization, file within 15 days of completing post-hospitalization treatment.",
        "Specified which two deadlines are requested."),
    'development-107': (
        "Under Care Supreme, what caps liability for a particular benefit per insured person during a policy year, and what interest applies if an investigated claim is delayed beyond 45 days?",
        "The cap is the sum insured stated in the schedule for that benefit and person. Beyond 45 days, interest is payable at 2% above the bank rate from claim intimation to payment.",
        "Used distinct benefit and investigation provisions."),
    'development-108': (
        "I am considering AYUSH care and a digital add-on with Cholamandalam MS Flexi Health. Where must I receive AYUSH treatment and how are digital add-on claims handled?",
        "Treatment must be at a defined AYUSH hospital or AYUSH day care centre. The add-on handles claims only on a cashless basis via the digital platform, subject to its terms.",
        "Separated unrelated preauthorization and AYUSH terms."),
    'development-114': (
        "SBI General Health Alpha personal accident disablement occurrence window and emergency hospitalization claim notification deadline",
        "The disablement must occur within 12 months of the accident. Emergency hospitalization must be reported within 24 hours.",
        "Distinguished the two timing requirements."),
    'development-115': (
        "ACKO Health III Platinum mein age kaise calculate hoti hai, aur HDFC ERGO Optima Secure mein dependent child ki minimum entry age kya hai?",
        "ACKO measures age at the last birthday. HDFC ERGO sets a minimum entry age of 91 days for a dependent child.",
        "Replaced an inference from missing text with an explicit age definition."),
}
