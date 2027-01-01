(function () {
  var select = document.getElementById("city-select");
  var status = document.getElementById("city-status");
  var viewButton = document.getElementById("load-city");
  var liveButton = document.getElementById("live-inference");
  var searchInput = document.getElementById("city-search");
  var searchButton = document.getElementById("search-world");
  var results = document.getElementById("city-results");
  var cityNames = {
    islamabad: "Islamabad",
    karachi: "Karachi",
    lahore: "Lahore",
    peshawar: "Peshawar",
    quetta: "Quetta",
    faisalabad: "Faisalabad",
    multan: "Multan"
  };
  var loading = false;
  var selectedLocation = null;

  function setStatus(message, tone) {
    status.textContent = message || "";
    status.className = "status" + (tone ? " is-" + tone : "");
  }

  function setLoading(value) {
    loading = value;
    viewButton.disabled = value;
    liveButton.disabled = value;
    liveButton.classList.toggle("is-spinning", value);
    var finder = document.querySelector(".city-finder");
    if (finder) finder.setAttribute("aria-busy", String(value));
    select.disabled = value;
    searchInput.disabled = value;
    searchButton.disabled = value;
    results.querySelectorAll("button").forEach(function (button) {
      button.disabled = value;
    });
    document.querySelectorAll(".city-shortcut").forEach(function (button) {
      button.disabled = value;
    });
  }

  function renderCityDetails(data) {
    var cityId = data.city_id || "islamabad";
    if (cityId === "worldwide") {
      var option = select.querySelector('option[data-worldwide="true"]');
      if (!option) {
        option = document.createElement("option");
        option.dataset.worldwide = "true";
        option.value = "worldwide";
        select.insertBefore(option, select.firstChild);
      }
      option.textContent = data.city || "Worldwide location";
      select.value = "worldwide";
    } else if (cityNames[cityId]) {
      var customOption = select.querySelector('option[data-worldwide="true"]');
      if (customOption) customOption.remove();
      select.value = cityId;
    }
    document.querySelectorAll(".city-shortcut").forEach(function (button) {
      button.setAttribute("aria-pressed", String(button.dataset.city === cityId));
    });
    document.getElementById("live-title").textContent =
      (data.city || cityNames[cityId] || "City") + " forecast · " +
      (data.city_live ? "live" : "published");
    var note = document.getElementById("city-model-note");
    if (note) {
      note.textContent = data.model_note ||
        "Model scores are validated against Islamabad training history.";
    }
    var reportStatus = document.getElementById("report-status");
    if (reportStatus) {
      reportStatus.textContent = data.report_status === "llm"
        ? "News-style weather bulletin · Groq"
        : data.report_status === "deterministic_fallback"
          ? "Weather summary · deterministic fallback"
          : data.report_status === "unavailable"
            ? "Report unavailable for this update"
            : "Published weather bulletin";
    }
    if (!Array.isArray(data.alerts) || data.alerts.length === 0) {
      document.getElementById("alerts-list").innerHTML =
        '<div class="empty">No active weather alerts for this forecast window.</div>';
    }
    var advisories = data.audience_advisories || {};
    var hasGuidance = Object.keys(advisories).some(function (key) {
      var value = advisories[key];
      return Array.isArray(value) ? value.some(Boolean) : Boolean(value);
    });
    if (!hasGuidance) {
      document.getElementById("advisories").innerHTML =
        '<div class="empty">No additional audience guidance is needed for this forecast.</div>';
    }
    if (data.city_live) {
      var shapStatus = document.getElementById("shap-status");
      var limeStatus = document.getElementById("lime-status");
      if (shapStatus && data.shap_explanation && data.shap_explanation.status === "ok") {
        shapStatus.textContent = "Live SHAP explanation for " + (data.city || cityNames[cityId]) + ".";
      }
      if (limeStatus && data.lime_explanation && data.lime_explanation.status === "ok") {
        limeStatus.textContent = "Live LIME explanation for " + (data.city || cityNames[cityId]) + ".";
      }
    }
    var historyNote = document.querySelector("#panel-analysis .sub");
    if (historyNote) {
      historyNote.textContent = data.history_status === "unavailable"
        ? "Recent city history is temporarily unavailable; forecast data is still shown."
        : "Source-verified recent observations for " + (data.city || cityNames[cityId]) +
          "; forecast hours are excluded.";
    }
  }

  function loadSelectedCity() {
    if (loading) return;
    var cityId = select.value;
    var cityName = selectedLocation
      ? selectedLocation.name
      : cityNames[cityId] || "selected city";
    setStatus("Loading " + cityName + " forecast, history and alerts…", "loading");
    document.getElementById("live-status").textContent = "Fetching current city data…";
    setLoading(true);
    fetch("/api/live", {
      method: "POST",
      headers: {"Accept": "application/json", "Content-Type": "application/json"},
      body: JSON.stringify(selectedLocation
        ? {location: selectedLocation}
        : {city_id: cityId})
    }).then(function (response) {
      return response.text().then(function (text) {
        var payload;
        try {
          payload = JSON.parse(text);
        } catch (_error) {
          var contentType = response.headers.get("content-type") || "unknown content type";
          throw new Error(
            "Weather service returned non-JSON (HTTP " + response.status + ", " +
            contentType + "). Run `python scripts/dev_server.py` for local API features."
          );
        }
        if (!response.ok) throw new Error(payload.error || "Request failed (" + response.status + ")");
        return payload;
      });
    }).then(function (payload) {
      if (typeof window.render !== "function") throw new Error("Dashboard renderer is unavailable.");
      window.render(payload);
      renderCityDetails(payload);
      var completed = "Loaded " + (payload.city || cityName) + " at " +
        new Intl.DateTimeFormat(undefined, {
          timeZone: payload.timezone || "UTC",
          hour: "2-digit",
          minute: "2-digit"
        }).format(new Date(payload.generated_at)) + ".";
      setStatus(completed, "ok");
      document.getElementById("live-status").textContent = completed;
    }).catch(function (error) {
      var current = window.snapshot && window.snapshot.city_id || "islamabad";
      if (cityNames[current]) {
        select.value = current;
        selectedLocation = null;
      }
      setStatus("Couldn't load " + cityName + ": " + error.message +
        ". The previous city view is still shown.", "error");
      document.getElementById("live-status").textContent = "Previous city view kept; retry when the service is available.";
    }).finally(function () {
      setLoading(false);
    });
  }

  function searchWorld() {
    if (loading) return;
    var query = searchInput.value.trim();
    if (query.length < 2) {
      setStatus("Enter at least two characters to search worldwide.", "error");
      searchInput.focus();
      return;
    }
    results.replaceChildren();
    setStatus("Searching worldwide for " + query + "…", "loading");
    setLoading(true);
    fetch("/api/cities?q=" + encodeURIComponent(query), {
      headers: {"Accept": "application/json"}
    }).then(function (response) {
      return response.text().then(function (text) {
        var payload;
        try {
          payload = JSON.parse(text);
        } catch (_error) {
          var contentType = response.headers.get("content-type") || "unknown content type";
          throw new Error(
            "City search returned non-JSON (HTTP " + response.status + ", " +
            contentType + "). Run `python scripts/dev_server.py` for local API functions."
          );
        }
        if (!response.ok) throw new Error(payload.error || "Search failed (" + response.status + ")");
        return payload;
      });
    }).then(function (payload) {
      var locations = payload.results || [];
      if (!locations.length) {
        var empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = "No matching locations found. Try a nearby city or a more specific name.";
        results.appendChild(empty);
        setStatus("No matching locations found.", "");
        return;
      }
      locations.forEach(function (location) {
        var button = document.createElement("button");
        var name = document.createElement("strong");
        var details = document.createElement("span");
        var parts = [location.admin1, location.country].filter(Boolean);
        button.type = "button";
        button.className = "city-result";
        button.setAttribute("role", "option");
        button.setAttribute("aria-selected", "false");
        name.textContent = location.name;
        details.textContent = parts.join(", ") || "Location";
        button.appendChild(name);
        button.appendChild(details);
        button.addEventListener("click", function () {
          selectedLocation = {
            name: [location.name].concat(parts).join(", "),
            latitude: location.latitude,
            longitude: location.longitude,
            timezone: location.timezone || "UTC"
          };
          loadSelectedCity();
        });
        results.appendChild(button);
      });
      setStatus("Choose a location to load its forecast and dashboard details.", "ok");
    }).catch(function (error) {
      setStatus("Worldwide search failed: " + error.message +
        ". The current dashboard view is unchanged.", "error");
    }).finally(function () {
      setLoading(false);
    });
  }

  window.loadSelectedCity = loadSelectedCity;
  viewButton.addEventListener("click", loadSelectedCity);
  searchButton.addEventListener("click", searchWorld);
  searchInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter") {
      event.preventDefault();
      searchWorld();
    } else if (event.key === "Escape") {
      results.replaceChildren();
      setStatus("", "");
    }
  });
  select.addEventListener("change", function () {
    if (select.value !== "worldwide") selectedLocation = null;
  });
  document.querySelectorAll(".city-shortcut").forEach(function (button) {
    button.addEventListener("click", function () {
      selectedLocation = null;
      select.value = button.dataset.city;
      loadSelectedCity();
    });
  });
  var currentSnapshot = window.snapshot;
  if (currentSnapshot) renderCityDetails(currentSnapshot);
  window.onCityRendered = renderCityDetails;
})();
