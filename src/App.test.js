import { render, screen, act } from '@testing-library/react';
import App from './App';

let ctx;
let originalImage;

function mockData(overrides = {}) {
  return {
    image: 'ZmFrZQ==',
    timestamp: 1700000000,
    objects: [
      { box: [10, 20, 110, 220], label: 'car', confidence: 0.9, description: 'a red car' },
    ],
    ...overrides,
  };
}

function resolveFetchWith(payload) {
  global.fetch = jest.fn(() =>
    Promise.resolve({ json: () => Promise.resolve(payload) })
  );
}

// Flush pending promise microtasks (fetch chain + image onload).
async function flushPromises() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
  });
}

beforeEach(() => {
  jest.useFakeTimers();

  ctx = {
    drawImage: jest.fn(),
    strokeRect: jest.fn(),
    fillText: jest.fn(),
    strokeStyle: '',
    lineWidth: 0,
    fillStyle: '',
    font: '',
  };
  jest
    .spyOn(HTMLCanvasElement.prototype, 'getContext')
    .mockReturnValue(ctx);

  // App assigns img.onload *after* setting img.src, so fire onload
  // asynchronously (microtask) once the handler is attached.
  originalImage = global.Image;
  global.Image = class {
    constructor() {
      this.width = 100;
      this.height = 200;
      this.onload = null;
      this._src = '';
    }
    set src(value) {
      this._src = value;
      Promise.resolve().then(() => {
        if (typeof this.onload === 'function') this.onload();
      });
    }
    get src() {
      return this._src;
    }
  };
});

afterEach(() => {
  jest.runOnlyPendingTimers();
  jest.useRealTimers();
  jest.restoreAllMocks();
  global.Image = originalImage;
  delete global.fetch;
});

test('renders the static dashboard layout with no data', () => {
  resolveFetchWith(null);

  render(<App />);

  expect(screen.getByText(/Live CCTV/i)).toBeInTheDocument();
  expect(screen.getByText(/AI Descriptions/i)).toBeInTheDocument();
  expect(screen.getByText(/Last Update:/i)).toBeInTheDocument();
  expect(screen.getByText('N/A')).toBeInTheDocument();
});

test('polls the backend and renders detected objects', async () => {
  resolveFetchWith(mockData());

  render(<App />);

  await act(async () => {
    jest.advanceTimersByTime(500);
  });
  await flushPromises();

  expect(global.fetch).toHaveBeenCalledWith('http://localhost:5000/latest');
  expect(screen.getByText('car')).toBeInTheDocument();
  expect(screen.getByText('a red car')).toBeInTheDocument();
  // Timestamp is formatted instead of showing the N/A placeholder.
  expect(screen.queryByText('N/A')).not.toBeInTheDocument();
});

test('draws the image and bounding boxes onto the canvas', async () => {
  resolveFetchWith(mockData());

  render(<App />);

  await act(async () => {
    jest.advanceTimersByTime(500);
  });
  await flushPromises();

  expect(ctx.drawImage).toHaveBeenCalled();
  expect(ctx.strokeRect).toHaveBeenCalledWith(10, 20, 100, 200);
  expect(ctx.fillText).toHaveBeenCalledWith('car (0.9)', 10, 15);
});

test('shows a fallback message when no objects are detected', async () => {
  resolveFetchWith(mockData({ objects: [], image: null }));

  render(<App />);

  await act(async () => {
    jest.advanceTimersByTime(500);
  });
  await flushPromises();

  expect(screen.getByText('No objects detected')).toBeInTheDocument();
});

test('clears the polling interval on unmount', () => {
  resolveFetchWith(null);
  const clearIntervalSpy = jest.spyOn(global, 'clearInterval');

  const { unmount } = render(<App />);
  unmount();

  expect(clearIntervalSpy).toHaveBeenCalled();
});
