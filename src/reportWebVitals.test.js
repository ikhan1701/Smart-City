import reportWebVitals from './reportWebVitals';

const mockGetCLS = jest.fn();
const mockGetFID = jest.fn();
const mockGetFCP = jest.fn();
const mockGetLCP = jest.fn();
const mockGetTTFB = jest.fn();

jest.mock('web-vitals', () => ({
  getCLS: (cb) => mockGetCLS(cb),
  getFID: (cb) => mockGetFID(cb),
  getFCP: (cb) => mockGetFCP(cb),
  getLCP: (cb) => mockGetLCP(cb),
  getTTFB: (cb) => mockGetTTFB(cb),
}));

beforeEach(() => {
  jest.clearAllMocks();
});

test('does nothing when no callback is provided', async () => {
  reportWebVitals();
  await Promise.resolve();

  expect(mockGetCLS).not.toHaveBeenCalled();
  expect(mockGetFID).not.toHaveBeenCalled();
  expect(mockGetFCP).not.toHaveBeenCalled();
  expect(mockGetLCP).not.toHaveBeenCalled();
  expect(mockGetTTFB).not.toHaveBeenCalled();
});

test('does nothing when the argument is not a function', async () => {
  reportWebVitals('not-a-function');
  await Promise.resolve();

  expect(mockGetCLS).not.toHaveBeenCalled();
});

test('registers every web-vitals metric with the provided callback', async () => {
  // Must be a plain function: reportWebVitals guards on `instanceof Function`,
  // and a jest.fn() (created in a separate realm) fails that check.
  const onPerfEntry = () => {};

  reportWebVitals(onPerfEntry);
  // Allow the dynamic import('web-vitals') promise chain to resolve.
  for (let i = 0; i < 10; i += 1) {
    // eslint-disable-next-line no-await-in-loop
    await new Promise((resolve) => setTimeout(resolve, 0));
  }

  expect(mockGetCLS).toHaveBeenCalledWith(onPerfEntry);
  expect(mockGetFID).toHaveBeenCalledWith(onPerfEntry);
  expect(mockGetFCP).toHaveBeenCalledWith(onPerfEntry);
  expect(mockGetLCP).toHaveBeenCalledWith(onPerfEntry);
  expect(mockGetTTFB).toHaveBeenCalledWith(onPerfEntry);
});
