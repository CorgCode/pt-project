const notice = document.querySelector('.pt-scene-error');

function showError(message) {
  if (!notice.isConnected) document.body.append(notice);
  notice.querySelector('#pt-scene-error-message').textContent = message;
  notice.hidden = false;
  document.documentElement.classList.add('pt-scene-failed');
}

function supportsWebGL() {
  const canvas = document.createElement('canvas');
  try {
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    return Boolean(gl);
  } catch {
    return false;
  }
}

if (supportsWebGL()) {
  const timeout = setTimeout(() => {
    showError('3D-сцена загружается слишком долго. Можно продолжить без неё.');
  }, 45000);

  window.__ptSceneReady = () => {
    clearTimeout(timeout);
    document.documentElement.classList.remove('pt-scene-failed');
    notice.hidden = true;
    document.body.classList.add('pt-scene-ready');
  };

  import('/_nuxt/iNjJ8EkR.js?pt-build=native-20261206-scroll2').catch(() => {
    clearTimeout(timeout);
    showError('3D-сцена не загрузилась. Можно продолжить без неё.');
  });
} else {
  showError('WebGL недоступен в этом браузере.');
}
