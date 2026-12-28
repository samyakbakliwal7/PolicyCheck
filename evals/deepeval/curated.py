"""Offline starter cases, one per insurer. Keep separate from generated runs."""
import os
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
os.environ["DEEPEVAL_DISABLE_UPDATE_CHECK"] = "1"
from deepeval.dataset import Golden, EvaluationDataset
from expand import read, write, OUT

CASES = {
'development': [
('renewal', 'Can ACKO Health III Platinum refuse renewal just because I made a claim?', 'No. Making a claim alone is not grounds for denying renewal.', 'Renewal cannot be denied'),
('claims', 'Aditya Birla Activ One cashless facility — where can I use it?', 'Cashless treatment is available only at network providers.', 'only at Our Network Providers'),
('pre-existing', 'If I select PED Wait Period Modification with Care Supreme, where do I find my revised waiting period?', 'The policy schedule specifies the period that replaces the standard 36 months under this wording.', '36 months'),
('exclusions', 'Can I use OP services under the Chola Flexi Health Supreme add-on during a break in insurance?', 'No. OP services under the add-on are unavailable during a break in insurance.', 'No OP Services'),
('coverage', 'Digit Health Insurance Policy mein Network Hospital Discount kis section par lagu hai?', 'It applies to the hospitalization cover under Section 1.', 'Optional Cover 2: Network Hospital Discount'),
('waiting', 'Under HDFC ERGO Optima Secure, how long is the specified disease or procedure waiting period and does it apply after an accident?', 'The period is 24 months of continuous coverage from inception of the first policy with the insurer. Claims arising from accidents are exempt from this exclusion.', '24 months of continuous coverage'),
('limits', 'ICICI Lombard Complete Health Insurance organ donor hospitalization — which limit applies to harvesting expenses?', 'The maximum is the Annual Sum Insured specified in the policy schedule, subject to the donor benefit conditions.', 'Annual Sum Insured'),
('limits', 'For New National Parivar Mediclaim, what percentage of the sum insured limits the relevant modern treatment component during the policy period?', 'The cap is 25% of the sum insured for the related procedure, component or medicine of each listed modern treatment.', '25% of the Sum Insured'),
('renewal', 'I want to migrate my Niva Bupa ReAssure 2.0 plan. When can the insurer underwrite my proposal based on the length of continuous cover?', 'The insurer may underwrite the migration proposal if continuous coverage is less than 36 months.', 'continuously covered for 36 months'),
('coverage', 'For SBI General Super Health Insurance, in what order are the base cover, Health Multiplier, Enhanced Cumulative Bonus and ReInsure used?', 'Base sum insured first, then Health Multiplier if applicable, Enhanced Cumulative Bonus if any, and finally ReInsure.', 'sequence of utilization'),
('exclusions', 'Would the TATA AIG MediCare Select hazardous sports exclusion apply to treatment needed because I competed professionally in motor racing?', 'Yes. Professional participation in motor racing is expressly listed in the hazardous or adventure sports exclusion.', 'motor racing'),
],
'test': [
('limits', 'How many claims can I make under the Health Limitless rider with Bajaj Allianz My Health Care Plan EDGE+ if I have a floater?', 'One claim over the lifetime of the base policy, even on a floater. After a claim the rider ceases and cannot be selected again at renewal.', 'one claim in the lifetime'),
('claims', 'Under Future Generali Health Absolute, where would an ectopic pregnancy operation supported by an ultrasound report be considered?', 'It would be considered under Section 2.1, Hospitalization Medical Expenses, rather than the maternity benefit.', 'Ectopic Pregnancy'),
('limits', 'IFFCO Tokio Health Protector Assure mein deductible se sum insured kam hota hai kya?', 'No. The deductible does not reduce the sum insured.', 'deductible does not reduce'),
('renewal', 'For ManipalCigna ProHealth Prime Active, if the renewal premium benefit applies but I change my benefits at renewal, who pays the premium?', 'The policyholder pays the entire premium if the policy benefits change.', 'complete premium will be paid'),
('waiting', 'My condition under New India Mediclaim has both a specified disease waiting period and a pre-existing disease waiting period. Which applies?', 'The longer of the two waiting periods applies.', 'longer of the two waiting periods'),
('coverage', 'What type of facility does Oriental Happy Family Floater Policy 2024 require for hospitalization under mental illness cover?', 'Hospitalization must be in a Mental Health Establishment as defined by the policy.', 'Hospitalization in Mental Health Establishment'),
('limits', 'Where is the cap for inpatient organ donor expenses set in IndusInd HealthGain, formerly Reliance Health Gain?', 'The policy schedule specifies the maximum amount for the donor expenses benefit.', 'amount specified in the Policy Schedule'),
('coverage', 'United India Family Medicare co-payment — what is the percentage applied to, and does it lower the sum insured?', 'The insured bears a specified percentage of the admissible claim amount. Co-payment does not reduce the sum insured.', 'percentage of the admissible claims amount'),
]}


def build():
    for split, cases in CASES.items():
        tasks = read(OUT / split / 'references.json')
        rows = []
        for t,(category,question,answer,anchor) in zip(tasks,cases):
            r = t['refs'][0]
            assert anchor in r['text'], t['id']
            meta = {k:v for k,v in r.items() if k!='text'}
            refs = [meta]
            contexts = [r['text']]
            if t['id']=='test-001':
                prev = read(OUT/'pages'/(r['sha256']+'.json'))[17]
                contexts.insert(0,prev[prev.index('5. Health Limitless'):])
                refs.insert(0,dict(meta,page=18))
            rows.append(Golden(input=question, expected_output=answer, context=contexts,
                        additional_metadata=dict(**meta,id=t['id'],category=category,
                            references=refs,review='assistant checked against PDF text')))
        dataset = EvaluationDataset(goldens=rows)
        assert len(dataset.goldens)==len(cases)
        write(OUT/'starter'/split/'goldens.json',[r.model_dump(mode='json',include={
            'input','expected_output','context','additional_metadata'}) for r in rows])
        print(split,len(rows))


if __name__=='__main__':
    build()
