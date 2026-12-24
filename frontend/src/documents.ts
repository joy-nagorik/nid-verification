import type { DocumentType } from './api'

/** Pages of one document; the API's own limit is Upload:MaxPages (5). */
export const MAX_PAGES = 5

/** The KYC documents read besides the NID, in the order the page shows them. */
export const DOCUMENTS: { id: DocumentType; title: string; short: string; hint: string; reads: string }[] = [
  {
    id: 'etin',
    title: 'e-TIN certificate',
    short: 'e-TIN',
    hint: 'The NBR e-TIN certificate: image or PDF.',
    reads: 'TIN, name, parents’ names, addresses, taxes circle and zone',
  },
  {
    id: 'bank',
    title: 'Bank cheque or statement',
    short: 'Bank',
    hint: 'A cheque leaf, or the statement’s first pages: images or PDF.',
    reads: 'bank, branch, account name and number, routing and cheque number, statement period and balances',
  },
  {
    id: 'income',
    title: 'Source of fund / income',
    short: 'Income',
    hint: 'Salary certificate, pay slip, tax return, trade licence…: images or PDF.',
    reads: 'kind of document, name, employer, designation, TIN, monthly or annual income, period',
  },
]

export const documentTitle = (type: DocumentType) => DOCUMENTS.find((d) => d.id === type)?.title ?? type
