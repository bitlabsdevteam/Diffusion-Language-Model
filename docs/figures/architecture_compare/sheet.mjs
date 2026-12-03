// Print these finished vector pages directly; each article is one A4 sheet.
export default {
  page: 'architecuture_compare.html',
  out: '../../../architecuture_compare.pdf',
  pageCount: 4,
  layers: '.architecture-page',
  pagesSelector: '.page',
  reduced: true,
  paper: { format: 'A4', landscape: true },
  name: 'ARM vs our DLM — classic Transformer architecture and parameters',
};
