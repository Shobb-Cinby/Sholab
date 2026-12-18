import { useEffect, useState } from 'react';

export type ThemeMode = 'light' | 'dark';

const STORAGE_KEY = 'cms_theme';

function getSystemTheme(): ThemeMode {
  if (typeof window === 'undefined' || !window.matchMedia) {
    return 'light';
  }
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function getInitialTheme(): { mode: ThemeMode; isManual: boolean } {
  if (typeof window === 'undefined') {
    return { mode: 'light', isManual: false };
  }
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored === 'light' || stored === 'dark') {
      return { mode: stored, isManual: true };
    }
  } catch {
    // Ignore storage access errors
  }
  return { mode: getSystemTheme(), isManual: false };
}

export function useTheme(): {
  theme: ThemeMode;
  toggleTheme: () => void;
  setTheme: (next: ThemeMode) => void;
} {
  const [{ mode, isManual }, setState] = useState(getInitialTheme);

  // Sync data-theme attribute on <html> when manually overridden
  useEffect(() => {
    const root = document.documentElement;
    if (isManual) {
      root.dataset.theme = mode;
    } else {
      delete root.dataset.theme;
    }
  }, [mode, isManual]);

  // Follow system prefers-color-scheme changes live (modern-web-guidance: dark-mode)
  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) {
      return;
    }
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const handleChange = (event: MediaQueryListEvent) => {
      setState((prev) => {
        if (prev.isManual) {
          return prev;
        }
        return { mode: event.matches ? 'dark' : 'light', isManual: false };
      });
    };
    media.addEventListener('change', handleChange);
    return () => {
      media.removeEventListener('change', handleChange);
    };
  }, []);

  const setTheme = (next: ThemeMode) => {
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore storage write errors
    }
    setState({ mode: next, isManual: true });
  };

  const toggleTheme = () => {
    setTheme(mode === 'dark' ? 'light' : 'dark');
  };

  return { theme: mode, toggleTheme, setTheme };
}
