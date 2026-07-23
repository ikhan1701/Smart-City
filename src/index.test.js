const mockRender = jest.fn();
const mockCreateRoot = jest.fn();
const mockReportWebVitals = jest.fn();

jest.mock('react-dom/client', () => ({
  createRoot: (...args) => mockCreateRoot(...args),
}));

jest.mock('./reportWebVitals', () => (...args) => mockReportWebVitals(...args));

// App does network polling via setInterval; stub it so importing index is inert.
jest.mock('./App', () => () => null);

beforeEach(() => {
  jest.clearAllMocks();
  jest.resetModules();
  mockCreateRoot.mockReturnValue({ render: mockRender });
  document.body.innerHTML = '<div id="root"></div>';
});

test('mounts the App into the #root element and reports web vitals', () => {
  const rootElement = document.getElementById('root');

  require('./index');

  expect(mockCreateRoot).toHaveBeenCalledTimes(1);
  expect(mockCreateRoot).toHaveBeenCalledWith(rootElement);
  expect(mockRender).toHaveBeenCalledTimes(1);
  expect(mockReportWebVitals).toHaveBeenCalledTimes(1);
});
