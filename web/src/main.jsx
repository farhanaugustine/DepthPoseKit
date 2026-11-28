import React from 'react';
import {createRoot} from 'react-dom/client';
import {Theme} from '@astryxdesign/core/theme';
import {defaultThemeSlug, themes} from './astryx-themes';
import Workspace from './Workspace';
import './style.css';

createRoot(document.getElementById('root')).render(
  <Theme theme={themes[defaultThemeSlug]}><Workspace /></Theme>,
);
