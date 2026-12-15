import bankMarketingData from './bankMarketing.json';
import germanCreditData from './germanCredit.json';
import bloodTransfusionData from './bloodTransfusion.json';

export type DatasetId = 'bank' | 'german' | 'transfusion';

export interface RawDataset {
  features: string[];
  X: number[][];
  y: number[];
}

export interface DatasetDescriptor {
  id: DatasetId;
  name: string;
  shortName: string;
  source: string;
  domain: string;
  totalRows: number;
  featureCount: number;
  positiveCount: number;
  negativeCount: number;
  positiveRate: number;
  imbalanceRatio: string;
  positiveLabel: string;
  negativeLabel: string;
  defaultCostFN: number;
  defaultCostFP: number;
  costUnitLabel: string;
  fnDescription: string;
  fpDescription: string;
  rationale: string;
  stakeholderContext: string;
  data: RawDataset;
}

function summarize(
  id: DatasetId,
  data: RawDataset,
  meta: Omit<
    DatasetDescriptor,
    'id' | 'data' | 'totalRows' | 'featureCount' | 'positiveCount' | 'negativeCount' | 'positiveRate' | 'imbalanceRatio'
  >
): DatasetDescriptor {
  const totalRows = data.y.length;
  const positiveCount = data.y.reduce((acc, v) => acc + (v === 1 ? 1 : 0), 0);
  const negativeCount = totalRows - positiveCount;
  const positiveRate = positiveCount / totalRows;
  const ratio = negativeCount / Math.max(1, positiveCount);

  return {
    id,
    ...meta,
    totalRows,
    featureCount: data.features.length,
    positiveCount,
    negativeCount,
    positiveRate,
    imbalanceRatio: `${ratio.toFixed(1)}:1`,
    data,
  };
}

export const DATASETS: Record<DatasetId, DatasetDescriptor> = {
  bank: summarize('bank', bankMarketingData as RawDataset, {
    name: 'UCI Bank Marketing (Term Deposit)',
    shortName: 'Bank Marketing',
    source: 'UCI Machine Learning Repository · Moro et al. (2014)',
    domain: 'Retail Banking & Campaign Targeting',
    positiveLabel: 'Subscribed (Yes)',
    negativeLabel: 'Not Subscribed (No)',
    defaultCostFN: 180,
    defaultCostFP: 18,
    costUnitLabel: '$',
    fnDescription: 'Missed term-deposit conversion (lost net interest margin)',
    fpDescription: 'Wasted outbound call center outreach to non-converter',
    rationale:
      'Only 11.5% of contacted retail banking clients subscribed to a term deposit, creating a severe 7.7:1 class imbalance. A naive classifier predicting "No" for every customer scores 88.5% accuracy yet captures 0% of revenue-generating conversions. Note: call duration is intentionally excluded to prevent post-hoc target leakage.',
    stakeholderContext:
      'Outbound telemarketing teams operate under strict call-center capacity budgets. Missing a likely subscriber (False Negative) sacrifices high-lifetime-value deposit margin, while contacting uninterested clients (False Positive) incurs agent labor and customer fatigue.',
  }),
  german: summarize('german', germanCreditData as RawDataset, {
    name: 'UCI Statlog German Credit Risk',
    shortName: 'German Credit Risk',
    source: 'UCI Machine Learning Repository · Prof. Dr. Hans Hofmann',
    domain: 'Consumer Lending & Credit Underwriting',
    positiveLabel: 'Credit Default (Bad)',
    negativeLabel: 'Repaid (Good)',
    defaultCostFN: 500,
    defaultCostFP: 100,
    costUnitLabel: '$',
    fnDescription: 'Approved loan that defaults (5x asymmetric loss per UCI cost matrix)',
    fpDescription: 'Rejected creditworthy applicant (lost interest & origination fee)',
    rationale:
      'Exactly 30.0% of applicants in this benchmark lending portfolio represent high credit default risk (2.3:1 imbalance). Furthermore, the official Statlog benchmark specifies a 5:1 asymmetric cost matrix: approving a bad loan costs five times more than declining a good applicant.',
    stakeholderContext:
      'Credit risk committees must control portfolio loss rates without overly restricting loan origination volume. Adjusting the probability cutoff shifts the underwriting boundary between conservative default prevention and growth-oriented approval rates.',
  }),
  transfusion: summarize('transfusion', bloodTransfusionData as RawDataset, {
    name: 'UCI Blood Transfusion Service Center',
    shortName: 'Blood Transfusion',
    source: 'UCI Machine Learning Repository · Yeh et al. (2008)',
    domain: 'Healthcare Supply & Donor Retention',
    positiveLabel: 'Donated (March 2007)',
    negativeLabel: 'Did Not Donate',
    defaultCostFN: 120,
    defaultCostFP: 12,
    costUnitLabel: '$',
    fnDescription: 'Missed active donor during regional blood bank inventory shortfall',
    fpDescription: 'Unnecessary SMS/appointment scheduling outreach',
    rationale:
      'Only 23.8% of registered donors in the Hsin-Chu City Blood Transfusion Service Center dataset donated during the target campaign window (3.2:1 imbalance). Using RFMTC behavioral history (Recency, Frequency, Monetary volume, Tenure), models must identify repeat donors amidst infrequent visitors.',
    stakeholderContext:
      'Hospital blood banks face perishable inventory cycles where failing to mobilize likely donors creates critical supply gaps, whereas sending a reminder carries minimal marginal outreach cost.',
  }),
};

export const DATASET_ORDER: DatasetId[] = ['bank', 'german', 'transfusion'];
